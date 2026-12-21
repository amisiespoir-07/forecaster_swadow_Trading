"""HTTP API. T2.3: anyone can re-check that a locked forecast was not changed."""

from fastapi import FastAPI, HTTPException
from sqlalchemy import Engine, create_engine

from forecaster.config import Settings
from forecaster.lock.store import verify_forecast


def create_app(engine: Engine | None = None) -> FastAPI:
    db = engine or create_engine(Settings().database_url)
    app = FastAPI(title="forecaster")

    @app.get("/forecasts/{forecast_id}/verify")
    def verify(forecast_id: int) -> dict[str, int | bool]:
        with db.connect() as c:
            try:
                ok = verify_forecast(c, forecast_id)
            except LookupError:
                raise HTTPException(404, f"no forecast with id {forecast_id}") from None
        return {"id": forecast_id, "verified": ok}

    return app
