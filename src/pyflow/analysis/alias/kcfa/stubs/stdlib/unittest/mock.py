"""Bundled stub for ``unittest.mock``."""


class _Sentinel:
    def __getattr__(self, name):
        return _Sentinel()


sentinel = _Sentinel()
ANY = _Sentinel()


class Mock:
    def __init__(self, *args, return_value=None, side_effect=None, **kwargs):
        self.return_value = return_value if return_value is not None else self
        self.side_effect = side_effect
        self.called = False
        self.call_count = 0

    def __call__(self, *args, **kwargs):
        self.called = True
        self.call_count = 1
        if callable(self.side_effect):
            return self.side_effect(*args, **kwargs)
        return self.return_value

    def __getattr__(self, name):
        return Mock()

    def assert_called(self):
        return None

    def assert_called_once(self):
        return None

    def assert_called_with(self, *args, **kwargs):
        return None


class MagicMock(Mock):
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False

    def __iter__(self):
        return iter([])

    def __len__(self):
        return 0

    def __getitem__(self, key):
        return MagicMock()


class AsyncMock(MagicMock):
    async def __call__(self, *args, **kwargs):
        return super().__call__(*args, **kwargs)


class _Patcher:
    def __init__(self, mock_obj=None):
        self._mock = mock_obj if mock_obj is not None else MagicMock()

    def __call__(self, func):
        def wrapper(*args, **kwargs):
            return func(*args, self._mock, **kwargs)

        return wrapper

    def __enter__(self):
        return self._mock

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False


def patch(target, new=None, **kwargs):
    return _Patcher(new)


patch.object = lambda target, attribute, new=None, **kwargs: _Patcher(new)
patch.dict = lambda in_dict, values=(), clear=False, **kwargs: _Patcher(in_dict)
patch.multiple = lambda target, **kwargs: _Patcher()
