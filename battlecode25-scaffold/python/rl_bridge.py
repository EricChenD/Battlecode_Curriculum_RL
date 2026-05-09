# Shim so rl_bot/bot.py can `import rl_bridge` and get the real bridge module.
#
# This file lives on PYTHONPATH (/repo/battlecode25-scaffold/python) and is NOT
# inside the bot package directory, so it is NOT compiled with RestrictedPython.
#
# When the bot does `import rl_bridge`, Python finds this file first.
# We replace this module in sys.modules with the actual rl.bridge module so
# all attribute access (rl_bridge.model, rl_bridge.get_action, etc.) hits the
# live bridge globals that train.py set up.
import sys
import rl.bridge as _bridge
sys.modules[__name__] = _bridge
