"""
a2/comm.py - the communication layer, written by us.

Three ways for workers to combine their histograms (Assignment 1, Section 4C):

  LocalComm  - one worker, nothing to send (used by the single-machine baseline).
  RingComm   - workers form a ring; each only talks to its right-hand neighbour.
               * allreduce      = reduce-scatter + all-gather (every worker gets the full totals)
               * reduce_scatter = only the first half: each worker gets the totals for
                                  its own slice of the features (about half the data sent)
  StarComm   - every worker sends to the driver, the driver adds them up and sends
               the totals back ("gather at driver"), kept for comparison.

All three have the same methods, so the tree-building code does not care which one
it uses. Every message sent is counted (bytes, number of calls) and timed.

Messages travel through multiprocessing.Queue objects. A Queue never blocks the
sender, so all workers can send at the same moment without deadlocking.
"""
import time
import numpy as np


class CommStats:
    """Counts what a worker sends and how long it spends in communication."""

    def __init__(self):
        self.bytes_sent = 0
        self.bytes_received = 0
        self.calls = 0
        self.seconds = 0.0          # time inside collectives (sending + waiting for others)

    def as_dict(self):
        return {"bytes_sent": self.bytes_sent, "bytes_received": self.bytes_received,
                "calls": self.calls, "comm_seconds": self.seconds}


def feature_slices(d, P):
    """Split d features into P nearly equal, contiguous slices: [(start, end), ...]."""
    bounds = np.linspace(0, d, P + 1).round().astype(int)
    return [(int(bounds[k]), int(bounds[k + 1])) for k in range(P)]


# ----------------------------------------------------------------------------------
class LocalComm:
    """Single machine: the 'sum over workers' is just the array itself."""

    def __init__(self):
        self.rank, self.size = 0, 1
        self.stats = CommStats()

    def allreduce(self, arr):
        self.stats.calls += 1
        return arr

    def reduce_scatter(self, arr):
        """Histogram arrays have features on axis 1. One worker owns all features."""
        self.stats.calls += 1
        return arr, (0, arr.shape[1])

    def allgather_obj(self, obj):
        return [obj]

    def close(self):
        pass


# ----------------------------------------------------------------------------------
class RingComm:
    """
    Ring of P workers. Worker r sends only to worker (r+1) mod P and receives only
    from worker (r-1) mod P (inboxes[r] is worker r's mailbox).

    Ring AllReduce on an array split into P chunks (here: P slices of the features):
      Phase 1, reduce-scatter (P-1 steps): pass a chunk to the right, add the chunk that
               arrives from the left. Afterwards worker r holds the complete sum of
               chunk (r+1) mod P.
      Phase 2, all-gather (P-1 steps): pass the completed chunks around the ring so
               every worker ends up with every complete chunk.
    Each worker sends about 2(P-1)/P of the array in total, whatever P is.
    """

    def __init__(self, rank, size, inboxes):
        self.rank, self.size = rank, size
        self.inboxes = inboxes
        self.right = inboxes[(rank + 1) % size]
        self.inbox = inboxes[rank]
        self.stats = CommStats()

    # -- low-level send / receive (every byte is counted) --
    def _send(self, arr):
        self.right.put(arr)
        self.stats.bytes_sent += arr.nbytes

    def _recv(self):
        arr = self.inbox.get()
        self.stats.bytes_received += arr.nbytes
        return arr

    def _split(self, arr):
        sl = feature_slices(arr.shape[1], self.size)
        return [np.ascontiguousarray(arr[:, a:b]) for a, b in sl], sl

    def _reduce_scatter_phase(self, chunks):
        P, r = self.size, self.rank
        for step in range(P - 1):
            send_idx = (r - step) % P
            recv_idx = (r - step - 1) % P
            self._send(chunks[send_idx])
            chunks[recv_idx] = chunks[recv_idx] + self._recv()
        return (r + 1) % P                       # the chunk this worker now owns

    def _allgather_phase(self, chunks):
        P, r = self.size, self.rank
        for step in range(P - 1):
            send_idx = (r + 1 - step) % P
            recv_idx = (r - step) % P
            self._send(chunks[send_idx])
            chunks[recv_idx] = self._recv()

    # -- collectives used by the tree builder --
    def allreduce(self, arr):
        """Every worker returns the element-wise sum of all workers' arrays."""
        t0 = time.perf_counter()
        self.stats.calls += 1
        if self.size > 1:
            chunks, _ = self._split(arr)
            self._reduce_scatter_phase(chunks)
            self._allgather_phase(chunks)
            arr = np.concatenate(chunks, axis=1)
        self.stats.seconds += time.perf_counter() - t0
        return arr

    def reduce_scatter(self, arr):
        """Each worker returns the summed histogram for ITS slice of the features only."""
        t0 = time.perf_counter()
        self.stats.calls += 1
        if self.size == 1:
            out = (arr, (0, arr.shape[1]))
        else:
            chunks, sl = self._split(arr)
            own = self._reduce_scatter_phase(chunks)
            out = (chunks[own], sl[own])
        self.stats.seconds += time.perf_counter() - t0
        return out

    def allgather_obj(self, obj):
        """Every worker gets the list [obj_0, ..., obj_{P-1}] (small Python objects)."""
        t0 = time.perf_counter()
        P, r = self.size, self.rank
        items = [None] * P
        items[r] = obj
        for step in range(P - 1):
            send_idx = (r - step) % P
            recv_idx = (r - step - 1) % P
            self.right.put(items[send_idx])
            items[recv_idx] = self.inbox.get()
        self.stats.seconds += time.perf_counter() - t0
        return items

    def close(self):
        pass


# ----------------------------------------------------------------------------------
class StarComm:
    """
    Gather at the driver: each worker sends its array to the driver, the driver adds
    them up and sends the total back to every worker. The driver's own loop is
    run_star_driver() below.
    """

    def __init__(self, rank, size, inboxes, driver_queue):
        self.rank, self.size = rank, size
        self.inbox = inboxes[rank]
        self.driver_queue = driver_queue
        self.stats = CommStats()

    def allreduce(self, arr):
        t0 = time.perf_counter()
        self.stats.calls += 1
        self.driver_queue.put(("sum", self.rank, arr))
        self.stats.bytes_sent += arr.nbytes
        out = self.inbox.get()
        self.stats.bytes_received += out.nbytes
        self.stats.seconds += time.perf_counter() - t0
        return out

    def reduce_scatter(self, arr):
        raise NotImplementedError("Star (gather at driver) is only used with allreduce.")

    def allgather_obj(self, obj):
        t0 = time.perf_counter()
        self.driver_queue.put(("gather", self.rank, obj))
        out = self.inbox.get()
        self.stats.seconds += time.perf_counter() - t0
        return out

    def close(self):
        self.driver_queue.put(("done", self.rank, None))


def run_star_driver(P, inboxes, driver_queue):
    """
    The driver's side of StarComm. It waits for one message from every worker,
    adds the arrays (in worker order, so the result is the same every time), and sends
    the total back to all workers. Returns how many bytes the driver received.
    """
    received = 0
    done = 0
    while done < P:
        msgs = {}
        while len(msgs) < P - done:
            kind, rank, payload = driver_queue.get()
            if kind == "done":
                done += 1
                continue
            msgs[rank] = (kind, payload)
        if not msgs:
            break
        kinds = {k for k, _ in msgs.values()}
        ranks = sorted(msgs)
        if kinds == {"sum"}:
            total = msgs[ranks[0]][1].copy()
            for r in ranks[1:]:
                total += msgs[r][1]
            received += sum(msgs[r][1].nbytes for r in ranks)
            for r in ranks:
                inboxes[r].put(total)
        elif kinds == {"gather"}:
            items = [msgs[r][1] for r in ranks]
            for r in ranks:
                inboxes[r].put(items)
    return received
