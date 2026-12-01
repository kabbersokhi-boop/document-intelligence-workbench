"""Run one Streamlit ingestion job off the UI thread."""

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from threading import Event, Lock
from uuid import uuid4


@dataclass
class IngestionJob:
    label: str
    cancelled: Event = field(default_factory=Event)
    progress: str = "Waiting to read the PDF"
    id: str = field(default_factory=lambda: uuid4().hex)
    future: Future = field(init=False, repr=False)

    def update(self, message: str) -> None:
        self.progress = message


class IngestionJobs:
    def __init__(self) -> None:
        self._lock = Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pdf-ingest")
        self.current = None

    @property
    def active(self) -> bool:
        return self.current is not None and not self.current.future.done()

    def start(self, label, task) -> bool:
        with self._lock:
            if self.active:
                return False
            job = IngestionJob(label)
            job.future = self._executor.submit(task, job)
            self.current = job
            return True
