"""TV-regularized MBIR reconstruction package for Zeiss Versa cone-beam CT."""

from .windows_cuda_env import configure_cuda_env_for_current_python


configure_cuda_env_for_current_python()

__version__ = "0.1.0"
