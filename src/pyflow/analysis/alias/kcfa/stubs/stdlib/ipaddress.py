"""Bundled stub for ``ipaddress``."""


class AddressValueError(ValueError):
    pass


class NetmaskValueError(ValueError):
    pass


class _BaseAddress:
    def __init__(self, address):
        self._address = address
        self.version = 4
        self.is_private = False
        self.is_global = True
        self.is_multicast = False
        self.is_loopback = False
        self.is_link_local = False
        self.is_reserved = False
        self.is_unspecified = False
        self.packed = b""
        self.exploded = str(address)
        self.compressed = str(address)

    def __str__(self):
        return str(self._address)

    def __int__(self):
        return 0


class IPv4Address(_BaseAddress):
    version = 4


class IPv6Address(_BaseAddress):
    version = 6


class _BaseNetwork:
    def __init__(self, address, strict=True):
        self._address = address
        self.version = 4
        self.network_address = IPv4Address("0.0.0.0")
        self.broadcast_address = IPv4Address("0.0.0.0")
        self.netmask = IPv4Address("255.255.255.255")
        self.prefixlen = 32
        self.num_addresses = 1
        self.is_private = False
        self.is_global = True

    def hosts(self):
        return iter([self.network_address])

    def subnets(self, prefixlen_diff=1, new_prefix=None):
        return iter([self])

    def overlaps(self, other):
        return False

    def __contains__(self, other):
        return True

    def __iter__(self):
        return iter([self.network_address])

    def __str__(self):
        return str(self._address)


class IPv4Network(_BaseNetwork):
    version = 4


class IPv6Network(_BaseNetwork):
    version = 6


class IPv4Interface(IPv4Address):
    def __init__(self, address):
        super().__init__(address)
        self.ip = IPv4Address(address)
        self.network = IPv4Network(address)


class IPv6Interface(IPv6Address):
    def __init__(self, address):
        super().__init__(address)
        self.ip = IPv6Address(address)
        self.network = IPv6Network(address)


def ip_address(address):
    return IPv4Address(address)


def ip_network(address, strict=True):
    return IPv4Network(address, strict=strict)


def ip_interface(address):
    return IPv4Interface(address)
