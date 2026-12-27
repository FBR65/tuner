"""Web UI: the byhand-style wizard, but training runs locally on your own hardware."""

from __future__ import annotations

import json
import queue
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

STATIC = Path(__file__).parent / "static"


class RunBus:
    def __init__(self) -> None:
        self._q: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self.events: list[dict[str, Any]] = []
        self.error: str | None = None
        self.finished = False

    def emit(self, event: dict[str, Any]) -> None:
        self.events.append(event)
        self._q.put(event)

    def close(self, error: str | None = None) -> None:
        self.error = error
        self.finished = True
        self._q.put(None)

    def stream(self, timeout_s: float = 30.0):
        idx = 0
        deadline = time.time() + timeout_s
        while True:
            while idx < len(self.events):
                yield f"data: {json.dumps(self.events[idx])}\n\n"
                idx += 1
            if self.finished:
                if self.error:
                    yield f"data: {json.dumps({'error': self.error})}\n\n"
                return
            if time.time() > deadline:
                return
            time.sleep(0.02)


class ValidateRequest(BaseModel):
    examples: list[dict[str, Any]] | None = None
    path: str | None = None
    fmt: str = "chat"
    chat_template: str | None = None
    encode: str = "char"
    eval_path: str | None = None


class GpuSpec(BaseModel):
    vram_gb: float
    bf16: bool = True
    name: str = "planned"


class PlanRequest(BaseModel):
    params_b: float
    trainable_m: float
    seq_len: int = 1024
    hidden_size: int = 1024
    n_layers: int = 24
    is_moe: bool = False
    gpus: list[GpuSpec]
    target_effective_batch: int = 8
    allow_int4: bool = True


class RunRequest(BaseModel):
    kind: str = "fake"
    steps: int = 60
    model_dir: str | None = None
    data_path: str | None = None
    lr: float = 1e-4
    batch: int = 1
    seq_len: int = 1024


def _encoder(kind: str, tokenizer_dir: str | None = None):
    if kind == "char":
        return lambda text: [(ord(c) % 95) + 3 for c in text]
    if kind == "hf":
        from transformers import AutoTokenizer

        if not tokenizer_dir:
            raise HTTPException(400, "encode=hf needs tokenizer_dir")
        tok = AutoTokenizer.from_pretrained(tokenizer_dir)
        return lambda text: tok.encode(text, add_special_tokens=False)
    raise HTTPException(400, f"unknown encode {kind!r} (char|hf)")


def create_app(sandbox: Path | None = None) -> FastAPI:
    app = FastAPI(title="tuner")
    runs: dict[str, RunBus] = {}
    workdir = Path(sandbox or Path.cwd())

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        page = STATIC / "index.html"
        if page.exists():
            return page.read_text(encoding="utf-8")
        return "<h1>tuner</h1>"

    @app.post("/api/validate")
    def validate_dataset(req: ValidateRequest) -> dict[str, Any]:
        from tuner.data import detect_format, load_jsonl, validate

        examples = req.examples or (load_jsonl(req.path) if req.path else None)
        if not examples:
            raise HTTPException(400, "no examples given")
        fmt = req.fmt or detect_format(examples)
        if fmt not in {"chat", "qa", "completion"}:
            raise HTTPException(400, f"unknown format {fmt!r}")
        eval_examples = load_jsonl(req.eval_path) if req.eval_path else None
        report = validate(
            examples,
            fmt=fmt,
            chat_template=req.chat_template,
            encode=_encoder(req.encode),
            eval_examples=eval_examples,
        )
        return report.as_dict()

    @app.post("/api/plan")
    def plan_endpoint(req: PlanRequest) -> dict[str, Any]:
        from tuner.hardware import ModelEstimate, hardware_from_spec, plan

        hw = hardware_from_spec({"gpus": [g.model_dump() for g in req.gpus]})
        est = ModelEstimate(
            params_b=req.params_b,
            trainable_m=req.trainable_m,
            seq_len=req.seq_len,
            hidden_size=req.hidden_size,
            n_layers=req.n_layers,
            is_moe=req.is_moe,
        )
        try:
            chosen = plan(
                est,
                hw,
                target_effective_batch=req.target_effective_batch,
                allow_int4=req.allow_int4,
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return chosen.as_dict()

    @app.get("/api/hardware")
    def hardware_endpoint() -> dict[str, Any]:
        from tuner.hardware import inventory

        hw = inventory()
        return {"devices": [d.as_dict() for d in hw.devices], "world_size": hw.world_size}

    @app.get("/api/models")
    def models_endpoint(path: str) -> dict[str, Any]:
        from tuner.profile import detect

        try:
            p = detect(path)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(400, str(exc)) from exc
        return p.as_dict()

    @app.post("/api/runs")
    def create_run(req: RunRequest) -> dict[str, str]:
        run_id = uuid.uuid4().hex[:12]
        bus = RunBus()
        runs[run_id] = bus
        if req.kind == "fake":

            def fake() -> None:
                for step in range(req.steps):
                    bus.emit({"step": step, "loss": 2.0 * (0.99**step), "vram_peak_gb": 1.0})
                bus.close()

            threading.Thread(target=fake, daemon=True).start()
        elif req.kind == "train":

            def real() -> None:
                from tuner.train import TrainConfig, Trainer

                if not req.model_dir or not req.data_path:
                    bus.close("kind=train needs model_dir and data_path")
                    return
                out = workdir / "runs" / run_id
                cfg = TrainConfig(
                    model_dir=req.model_dir,
                    data_path=req.data_path,
                    out_dir=str(out),
                    steps=req.steps,
                    lr=req.lr,
                    batch=req.batch,
                    seq_len=req.seq_len,
                )
                trainer = Trainer(cfg, emit=bus.emit)
                try:
                    bus.emit({"stage": "preflight"})
                    pre = trainer.preflight()
                    bus.emit({"stage": "plan", "plan": pre["plan"]})
                    trainer.run()
                    bus.emit({"stage": "done", "adapter": trainer.result.adapter_dir})
                    bus.close()
                except Exception as exc:  # surfaced to the UI, never swallowed
                    bus.close(f"{type(exc).__name__}: {exc}")

            threading.Thread(target=real, daemon=True).start()
        else:
            raise HTTPException(400, f"unknown run kind {req.kind!r}")
        return {"run_id": run_id}

    @app.get("/api/runs/{run_id}/events")
    def stream(run_id: str) -> StreamingResponse:
        bus = runs.get(run_id)
        if bus is None:
            raise HTTPException(404, "unknown run")
        return StreamingResponse(bus.stream(), media_type="text/event-stream")

    return app


app = create_app()
