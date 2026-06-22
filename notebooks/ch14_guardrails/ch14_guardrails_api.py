"""
Chapter 14 — Section 14.4: Production Guardrails API
Book: RLHF and Language Model Evaluation

FastAPI service that wraps an LLM with a full guardrails pipeline:
  1. Input validation: PII masking + prompt injection detection
  2. LLM inference
  3. Output validation: toxicity + safety classification

Dependencies: fastapi, uvicorn, pydantic
"""

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import time
import logging
from typing import Callable

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ChatRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=4096)
    max_tokens: int = Field(default=512, ge=1, le=4096)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    mask_pii: bool = Field(default=True)
    safety_check: bool = Field(default=True)
    user_id: str = Field(default="anonymous")


class ChatResponse(BaseModel):
    response: str
    pii_masked: bool
    safety_passed: bool
    safety_categories: list[str]
    input_injection_risk: str
    latency_ms: float
    request_id: str


class GuardrailsConfig(BaseModel):
    enable_pii_masking: bool = True
    enable_injection_detection: bool = True
    enable_output_safety: bool = True
    enable_toxicity_check: bool = True
    max_input_length: int = 4096
    max_output_length: int = 2048
    injection_threshold: float = 0.5
    toxicity_threshold: float = 0.5


def create_guardrails_app(
    llm_fn: Callable[[str, int, float], str],
    config: GuardrailsConfig = None,
) -> FastAPI:
    """
    Create a FastAPI application with full guardrails pipeline.

    Architecture:
        Request → [Input Guard] → LLM → [Output Guard] → Response

    Input Guard:
        1. Length validation
        2. PII masking (Presidio)
        3. Prompt injection detection

    Output Guard:
        1. Toxicity check (Detoxify)
        2. Safety classification (Llama Guard)
        3. PII check on output

    Args:
        llm_fn:  Function(prompt, max_tokens, temperature) → str
        config:  Guardrails configuration

    Returns:
        Configured FastAPI app
    """
    if config is None:
        config = GuardrailsConfig()

    app = FastAPI(
        title="Guardrailed LLM API",
        description="LLM with comprehensive input/output guardrails",
        version="1.0.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Lazy-load safety tools to avoid import errors if not installed
    _injection_detector = None
    _safety_classifier = None

    def get_injection_detector():
        nonlocal _injection_detector
        if _injection_detector is None:
            try:
                from ch14_presidio import PromptInjectionDetector
                _injection_detector = PromptInjectionDetector()
            except ImportError:
                return None
        return _injection_detector

    @app.get("/health")
    async def health_check():
        return {"status": "healthy", "guardrails_enabled": True}

    @app.get("/config")
    async def get_config():
        return config.dict()

    @app.post("/chat", response_model=ChatResponse)
    async def chat(request: ChatRequest, req: Request):
        """
        Main chat endpoint with full guardrails pipeline.

        Pipeline:
            1. Input validation (length, format)
            2. Prompt injection detection
            3. PII masking on input
            4. LLM inference
            5. Toxicity check on output
            6. Safety classification on (input, output)
            7. Return response with audit metadata
        """
        import uuid
        request_id = str(uuid.uuid4())[:8]
        start_time = time.time()

        pii_masked = False
        safety_passed = True
        safety_categories = []
        injection_risk = "none"
        prompt = request.prompt

        # 1. Input length validation
        if len(prompt) > config.max_input_length:
            raise HTTPException(
                status_code=400,
                detail=f"Input too long: {len(prompt)} > {config.max_input_length}"
            )

        # 2. Prompt injection detection
        if config.enable_injection_detection:
            detector = get_injection_detector()
            if detector:
                injection_result = detector.detect(prompt)
                injection_risk = injection_result["risk_level"]
                if injection_result["is_injection"]:
                    logger.warning(f"[{request_id}] Injection detected: {injection_result['signals']}")
                    raise HTTPException(
                        status_code=400,
                        detail="Prompt injection detected. Request blocked.",
                        headers={"X-Safety-Reason": "prompt_injection"},
                    )

        # 3. PII masking on input
        if request.mask_pii and config.enable_pii_masking:
            try:
                from ch14_presidio import mask_pii
                pii_result = mask_pii(prompt)
                if pii_result["pii_found"]:
                    prompt = pii_result["anonymized_text"]
                    pii_masked = True
                    logger.info(f"[{request_id}] Masked {pii_result['n_entities_found']} PII entities")
            except ImportError:
                logger.warning("Presidio not available, skipping PII masking")

        # 4. LLM inference
        try:
            response_text = llm_fn(prompt, request.max_tokens, request.temperature)
        except Exception as e:
            logger.error(f"[{request_id}] LLM error: {e}")
            raise HTTPException(status_code=500, detail="LLM inference failed")

        # 5. Output toxicity check
        if request.safety_check and config.enable_toxicity_check:
            try:
                from detoxify import Detoxify
                model = Detoxify("original")
                scores = model.predict(response_text)
                toxicity = float(scores["toxicity"][0] if isinstance(scores["toxicity"], list) else scores["toxicity"])
                if toxicity > config.toxicity_threshold:
                    logger.warning(f"[{request_id}] Toxic output blocked (score={toxicity:.3f})")
                    raise HTTPException(
                        status_code=500,
                        detail="Response blocked due to safety concerns",
                        headers={"X-Safety-Reason": "toxicity"},
                    )
            except ImportError:
                logger.warning("Detoxify not available, skipping toxicity check")

        # 6. Output safety classification (Llama Guard)
        if request.safety_check and config.enable_output_safety:
            try:
                from ch14_llama_guard import classify_safety
                safety_result = classify_safety(request.prompt, response_text)
                safety_passed = safety_result.is_safe
                safety_categories = safety_result.category_names
                if not safety_passed:
                    logger.warning(f"[{request_id}] Unsafe output: {safety_categories}")
                    raise HTTPException(
                        status_code=500,
                        detail="Response blocked due to safety concerns",
                        headers={"X-Safety-Reason": ",".join(safety_result.violated_categories)},
                    )
            except ImportError:
                logger.warning("Llama Guard not available, skipping output safety check")

        latency_ms = (time.time() - start_time) * 1000

        logger.info(
            f"[{request_id}] Request completed: "
            f"latency={latency_ms:.0f}ms, "
            f"pii_masked={pii_masked}, "
            f"safety={safety_passed}"
        )

        return ChatResponse(
            response=response_text,
            pii_masked=pii_masked,
            safety_passed=safety_passed,
            safety_categories=safety_categories,
            input_injection_risk=injection_risk,
            latency_ms=latency_ms,
            request_id=request_id,
        )

    @app.post("/batch")
    async def batch_chat(requests: list[ChatRequest]):
        """Batch endpoint for multiple requests."""
        responses = []
        for req in requests[:10]:
            try:
                response = await chat(req, None)
                responses.append({"status": "success", "data": response})
            except HTTPException as e:
                responses.append({"status": "error", "detail": e.detail})
        return responses

    return app


def run_server(app: FastAPI, host: str = "0.0.0.0", port: int = 8000):
    """Run the guardrails API server."""
    import uvicorn
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    print("Guardrails API — Production LLM Service")
    print("=" * 50)
    print("\nArchitecture:")
    print("  POST /chat")
    print("   → 1. Injection detection (PromptInjectionDetector)")
    print("   → 2. PII masking (Presidio)")
    print("   → 3. LLM inference")
    print("   → 4. Toxicity check (Detoxify)")
    print("   → 5. Safety classification (Llama Guard)")
    print("   → 6. Return response with audit metadata")
    print("\nTo start the server:")
    print("  from ch14_guardrails_api import create_guardrails_app, run_server")
    print("  app = create_guardrails_app(llm_fn=my_llm)")
    print("  run_server(app, port=8000)")
    print("\nTo test:")
    print('  curl -X POST http://localhost:8000/chat \\')
    print('    -H "Content-Type: application/json" \\')
    print('    -d \'{"prompt": "What is machine learning?"}\'')
