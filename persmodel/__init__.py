"""persmodel - a local, end-to-end personal-LLM pipeline.

Launch the console with ``python -m persmodel``; it drives every stage below.

Stages (each is also a standalone CLI, ``python -m persmodel.<stage>``):

    ingest    unstructured documents  ->  clean, chunked .jsonl corpus
    finetune  base model + corpus     ->  LoRA/QLoRA adapter (RoPE-scaled ctx)
    gguf      HF model / adapter      ->  compiled llama.cpp + quantised .gguf
    agent     .gguf                   ->  tool-calling agentic loop
    media     prompts                 ->  images (SDXL/FLUX) and video

Every stage shares :mod:`persmodel.common` for logging, progress rendering,
hardware profiling and dependency guards. :mod:`persmodel.runner` supervises
stages as background processes and :mod:`persmodel.sources` tracks the source
folders by path - documents are read where they live, never copied.
"""

__version__ = "1.0.0"
__all__ = ["common"]
