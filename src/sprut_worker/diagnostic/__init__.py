"""Diagnostic program of the Sprut diagnostic image (sprut-contracts docs/diagnostic-protocol.md).

``python3 -I -m sprut_worker.diagnostic write <nonce>|read`` is the ENTRYPOINT of the Dockerfile
target ``diagnostic``. Standard library only: the diagnostic image holds this package, the
package root (``sprut_worker/__init__.py``, ``_version.py``) and nothing else of the worker (no
grpc, protobuf or torch), so nothing here may import another sprut_worker module.
"""
