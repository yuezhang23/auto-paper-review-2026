"""The model-agnostic LLM gateway — see saas/README.md's "Model gateway" section.

LiteLLM Router under an OpenAI-SDK-shaped facade (gateway.py), so an existing paperlib call
site gets cross-vendor auto-failover for free when a user opts into vendor="auto", with zero
changes outside saas/. registry.py is the one file that lists which vendor backs which model
group; everything else asks for a group, never a bare model name.
"""
