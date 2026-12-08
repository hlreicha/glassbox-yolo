# Security policy

## Reporting a vulnerability

Use GitHub's private vulnerability reporting feature if enabled for this repository. Otherwise contact the maintainers privately through an established channel. Avoid including exploit details, credentials or malicious checkpoint payloads in public issues.

## Checkpoints and datasets

Glassbox YOLO uses PyTorch's restricted `weights_only=True` deserialization by default. This reduces arbitrary-code execution risk but does not make arbitrary tensors or files inherently safe. Only load checkpoints from trusted sources. Never enable unrestricted loading for an unknown checkpoint. Official release assets are verified against pinned SHA-256 digests; the digests establish file integrity, not the provenance of training data or a model's suitability for deployment.

Treat image and annotation files as untrusted inputs, use current supported dependency versions, and run workloads with least privilege. Do not expose a shared writable model cache to untrusted users.
