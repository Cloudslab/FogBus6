from ...types import ComponentRole


class Discovered(set):
    def __init__(self, role: ComponentRole, portRange: tuple[int, int]):
        set.__init__(self)
        self.role = role
        self.portRange = portRange
