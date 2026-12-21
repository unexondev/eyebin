from __future__ import annotations

from dataclasses import dataclass, field
from threading import Thread, Condition, Event

from typing import Callable
from asyncio import Queue, AbstractEventLoop, QueueFull, wait_for

from .encoder import Encoder, UnsupportedFormatError

from comcam.stream import Stream, StreamFormat

# for debugging & test
import logging
from rich.pretty import pretty_repr

logger = logging.getLogger(__name__)


class BroadcastManager:
    """
    A multithread data distribution utility for
    broadcasting data to multiple receivers from streams.
    """

    def __init__(self,
                 options : BroadcastOptions,
                 event_loop : AbstractEventLoop | None = None,
                 encoder : Encoder | None = None
                 ):

        self._opts : BroadcastOptions = options

        self._loop : AbstractEventLoop | None = event_loop

        self._enc : Encoder | None = encoder

        self._mntd : set[Stream] = set()

        self._subs : dict[Stream, set[Subscriber]] = {}

        self._worker_ctxs : dict[Stream, WorkerContext] = {}

        self._fmts : dict[Stream, StreamFormat] = {}

        self._cond_sub = Condition()


    @property
    def encoder(self) -> Encoder | None:
        return self._enc


    def init_event_loop(self, event_loop : AbstractEventLoop):

        loop_cur = self._loop

        if loop_cur is not None and event_loop != loop_cur:
            raise RuntimeError("Event loop changed after initialized.")

        self._loop = event_loop


    def mounted_streams(self) -> set[Stream]:
        
        with self._cond_sub:
            return self._mntd.copy()


    def subscribers(self, stream : Stream) -> set[Subscriber] | None:

        with self._cond_sub:
            return self._subscribers(stream)


    def mount(self,
              stream : Stream,
              format : StreamFormat | None = None
              ) -> None:

        th_worker = Thread(
            target=self._worker, 
            args=(stream,), 
            daemon=True
            )

        ctx_worker = WorkerContext(th_worker)

        with self._cond_sub:

            self._mntd.add(stream)

            self._subs[stream] = set()

            self._worker_ctxs[stream] = ctx_worker

            if format is not None and self._enc is not None:
                self._fmts[stream] = format

        th_worker.start()

        logger.debug(
            "Stream mounted: %s\nCurrent mounted streams:\n%s\n"
            "Current subscribers for mounted streams:\n%s",
            id(stream),
            pretty_repr(self._mntd),
            pretty_repr(self._subs)
            )


    def unmount(self, stream : Stream) -> None:

        with self._cond_sub:
            self._unmount(stream)


    def unmount_all(self) -> None:

        with self._cond_sub:
            for stream in self._mntd:
                self._unmount(stream)


    def subscribe(self, stream : Stream) -> Subscriber | None:

        with self._cond_sub:

            subs = self._subscribers(stream)

            if subs is None:
            
                return None
            
            sub = Subscriber(maxsize=self._opts.subscriber_queue_maxsize)

            def _unsubscribe_locked(stream : Stream = stream, 
                                    subscriber : Subscriber = sub
                                    ):
                with self._cond_sub:
                    self._unsubscribe(stream, subscriber)

            sub.set_on_unsubscribe(_unsubscribe_locked)

            subs.add(sub)

            self._cond_sub.notify()

            logger.debug(
                "New subscriber (%s) has been added for stream: %s", 
                id(sub), 
                id(stream)
                )

            return sub


    def wait_subscribers_synced(self, stream : Stream) -> bool:

        with self._cond_sub:

            if stream not in self._mntd:
                
                return False

            ctx_worker = self._worker_ctxs[stream]

            event = ctx_worker.events.subs_synced

        event.clear()

        event.wait()

        return True
    

    def _subscribers(self, stream : Stream):
        """
        Must be called inside `with self._cond_sub:` block.
        """
    
        return self._subs.get(stream, None)


    def _unsubscribe(self, stream : Stream, subscriber : Subscriber):
        """
        Must be called inside `with self._cond_sub:` block.
        """

        subs = self._subscribers(stream)

        if subs is None:
            return False

        subs.discard(subscriber)

        logger.debug(
            "Subscriber (%s) has been removed from stream: %s",
            id(subscriber), 
            id(stream)
            )

        return True


    def _unmount(self, stream : Stream):
        """
        Must be called inside `with self._cond_sub:` block.
        """

        # delete from subscriber map if exists
        self._subs.pop(stream, None)

        # delete from mounted streams list if exists
        self._mntd.discard(stream)

        # delete from worker map if exists
        self._worker_ctxs.pop(stream, None)

        if self._enc is not None:
            self._fmts.pop(stream, None)

        # worker will stop automatically since we
        # removed the stream from mounted stream list
        
        logger.debug(
            "Stream unmounted: %s\nCurrent mounted streams:\n%s\n"
            "Current subscribers for mounted streams:\n%s",
            id(stream), 
            pretty_repr(self._mntd),
            pretty_repr(self._subs)
            )


    def _worker(self, stream : Stream):

        logger.debug(
            "New worker is just started for stream: %s",
            id(stream)
            )

        opts = self._opts

        with self._cond_sub:
            events = self._worker_ctxs[stream].events

        while True:

            with self._cond_sub:

                while True:

                    if stream not in self._mntd: # unmounted

                        logger.debug(
                            "Worker is being terminated for stream: %s", 
                            id(stream)
                            )

                        return self._unmount(stream)

                    if self._subscribers(stream) is not None: # got a subscriber
                        break

                    # wait while there is no subscribers
                    self._cond_sub.wait()

                events.subs_synced.set() # signal subscribers are about to synced

                subs = self._subscribers(stream).copy()

            # now we safely had subs, let's send them data 

            data = stream.wait(opts.wait_stream_duration_ms)

            if data is None:
                continue

            bs : bytes
            # format data if encoder exists and format is given
            if self._enc is not None:
                
                format = self._fmts.get(stream, None)
                
                if format is not None:
                    
                    try:
                        bs = self._enc.encode(data, format)
                    
                    except UnsupportedFormatError:        
                        with self._cond_sub:
                            self._unmount(stream)
                        raise
                
                else:
                    bs = data.tobytes()
            
            else:
                bs = data.tobytes()

            for sub in subs:

                self._loop.call_soon_threadsafe(
                    self._try_put_nowait, 
                    sub.queue, 
                    bs
                    )


    @staticmethod
    def _try_put_nowait(_queue : Queue, _item):
        try:
            _queue.put_nowait(_item)
        except QueueFull:
            # Drop oldest queued frame so slow consumers never accumulate
            # unbounded memory (critical on Jetson 8 GB unified RAM) or stale lag.
            try:
                _queue.get_nowait()
            except Exception:
                pass
            try:
                _queue.put_nowait(_item)
            except QueueFull:
                pass


class Subscriber:

    def __init__(self,
                 on_unsubscribe : Callable[[Subscriber], None] | None = None,
                 maxsize : int = 2
                 ):
        self.queue = Queue(maxsize=maxsize)
        self._unsub_cb = on_unsubscribe

    async def wait(self, timeout_ms : float | None = None) -> bytes | None:

        if timeout_ms is None:
            return await self.queue.get()

        try:
            return await wait_for(self.queue.get(), timeout_ms / 1000)
        
        except TimeoutError:
            return None

    def unsubscribe(self):
        unsub_cb = self._unsub_cb
        if unsub_cb:
            unsub_cb()

    def set_on_unsubscribe(self, on_unsubscribe : Callable[[Subscriber,], None]):
        self._unsub_cb = on_unsubscribe

    def __enter__(self) -> Subscriber:
        return self

    def __exit__(self, exc_type, exc, tb):
        self.unsubscribe()   


@dataclass(frozen=True)
class BroadcastOptions:
    wait_stream_duration_ms : int = 100 # 100 milliseconds by default
    subscriber_queue_maxsize : int = 2  # bounded queue prevents OOM on slow links


@dataclass(frozen=True)
class WorkerEvents:
    subs_synced : Event = field(default_factory=Event)


@dataclass(frozen=True)
class WorkerContext:
    thread : Thread
    events : WorkerEvents = field(default_factory=WorkerEvents)