"""Program of the CUDA smoke image (sprut-contracts docs/diagnostic-protocol.md section 7).

``python3 -I -m sprut_worker.cuda_smoke cuda <nonce>`` is the ENTRYPOINT of the Dockerfile target
``cuda-smoke``. That image holds this package, the package root, the stop handling it shares with
the diagnostic program (``sprut_worker/diagnostic/program.py``, standard library only) and the CUDA
build of torch, nothing else of the worker, so nothing here may import another sprut_worker module.
"""
