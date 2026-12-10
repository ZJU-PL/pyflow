class staticmethod:
    def __init__(self, func):
        self.__func__ = func

    def __get__(self, instance, owner=None):
        return self.__func__


class classmethod:
    def __init__(self, func):
        self.__func__ = func

    def __get__(self, instance, owner=None):
        if owner is None and instance is not None:
            owner = type(instance)

        def bound(*args, **kwargs):
            return self.__func__(owner, *args, **kwargs)

        return bound


class property:
    def __init__(self, fget=None, fset=None, fdel=None, doc=None):
        self.fget = fget
        self.fset = fset
        self.fdel = fdel
        self.__doc__ = doc

    def __get__(self, instance, owner=None):
        if instance is None:
            return self
        if self.fget is not None:
            return self.fget(instance)
        return None

    def __set__(self, instance, value):
        if self.fset is not None:
            self.fset(instance, value)

    def __delete__(self, instance):
        if self.fdel is not None:
            self.fdel(instance)

    def getter(self, fget):
        return property(fget, self.fset, self.fdel, self.__doc__)

    def setter(self, fset):
        return property(self.fget, fset, self.fdel, self.__doc__)

    def deleter(self, fdel):
        return property(self.fget, self.fset, fdel, self.__doc__)
