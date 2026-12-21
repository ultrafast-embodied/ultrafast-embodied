# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in this repository (such as unsafe deserialization, command injection in setup/benchmark scripts, or supply-chain integrity issues in pinned dependencies), please report it privately through GitHub Security Advisories (the **Security** tab of the repository) rather than opening a public issue.

Please include:

- Affected file path(s) and commit hash
- Steps to reproduce or proof of concept
- Potential impact and suggested mitigation (if known)

## Scope Notes

- Model weights, external source archives, and tool binaries fetched by `scripts/prepare_data.py`, `RUA/Lento-1.0/scripts/configure.py`, `RUA/Lento-1.0/scripts/compile_kernels.py`, and `VLA/GR00T-N1.7/scripts/quickstart.py` are pinned by commit hash and/or SHA-256 digest.
- Never commit API keys, Hugging Face tokens, SSH keys, or host-specific credentials to the repository.
