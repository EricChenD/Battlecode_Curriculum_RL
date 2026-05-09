"""
Multi-message-type comms for justwokeup_full.

Packs info into a single 32-bit int. The three message types carry different
payloads, but share a common 3-bit type tag + 8+8 bit x/y coordinates.

    bits 0-2   (3 bits): message type
    bits 3-10  (8 bits): x coordinate
    bits 11-18 (8 bits): y coordinate
    bits 19-20 (2 bits): subtype (tower category, or severity for requests)
    bits 21-31         : spare

Inspired by the 4-byte protocol described in the JustWokeUp post-mortem; the
field widths differ (we spend 8 bits per coord instead of their 6, since
Python has no bytecode budget to save).
"""

MSG_ALLY_TOWER = 0
MSG_ENEMY_TOWER = 1
MSG_MOPPER_REQUEST = 2
MSG_TOWER_DESTROYED = 3

TT_PAINT = 0
TT_MONEY = 1
TT_DEFENSE = 2


def pack(msg_type, x, y, subtype=0):
    return (
        (msg_type & 0x7)
        | ((x & 0xFF) << 3)
        | ((y & 0xFF) << 11)
        | ((subtype & 0x3) << 19)
    )


def unpack(raw):
    return (
        raw & 0x7,
        (raw >> 3) & 0xFF,
        (raw >> 11) & 0xFF,
        (raw >> 19) & 0x3,
    )


def tower_category_code(category):
    if category == "paint":
        return TT_PAINT
    if category == "money":
        return TT_MONEY
    if category == "defense":
        return TT_DEFENSE
    return TT_PAINT


def tower_category_from_code(code):
    if code == TT_PAINT:
        return "paint"
    if code == TT_MONEY:
        return "money"
    if code == TT_DEFENSE:
        return "defense"
    return "paint"


def tower_category_of_unit_type(unit_type):
    name = str(unit_type).upper()
    if "PAINT" in name:
        return "paint"
    if "MONEY" in name:
        return "money"
    if "DEFENSE" in name:
        return "defense"
    return "paint"
