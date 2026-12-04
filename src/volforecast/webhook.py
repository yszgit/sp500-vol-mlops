from threading import Lock

from fastapi import BackgroundTasks, FastAPI

from volforecast.flow import training_flow

app = FastAPI()
training_lock = Lock()


def run_training():
    try:
        training_flow()
    finally:
        training_lock.release()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/drift-webhook")
def drift_webhook(background_tasks: BackgroundTasks):

    if not training_lock.acquire(blocking=False):
        return {"status": "training_already_running"}

    background_tasks.add_task(run_training)

    return {"status": "training_triggered"}
