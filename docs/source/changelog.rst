Changelog
=========

X.Y.Z (DD-MM-YYYY)
------------------
* Build with hatchling instead of uv_build
* ``np.fft.fft``, ``ifft``, ``rfft`` and ``irfft`` now take N-D arrays
  and transform along ``axis``, matching NumPy. Before this fix, input
  with more than one dimension gave wrong results or crashed the process:
  re-run anything that passed such input
* Transform every row of an array in one call of NumPy's FFT loop,
  rather than one call per transform, matching ``np.fft``'s speed on
  batched transforms
* Issue a ``UfuncLayoutWarning`` and leave the FFT overloads unregistered
  on unsupported NumPy builds
* Support free-threaded Python
* Raise a ``RuntimeError`` asking for the Numba cache to be cleared when
  cached code was compiled under a different NumPy version
* Test against the oldest supported NumPy, free-threaded Python 3.14t,
  and nightly NumPy on a schedule
* Retest in github actions to ensure caching works (:pr:`2`)

0.0.1 (02-04-2026)
------------------
* Initial release
* Add github actions and pre-commit hooks (:pr:`1`)
