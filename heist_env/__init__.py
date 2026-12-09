"""
The Heist environment package. Importing it registers Heist-v0 with
gymnasium, so gym.make and the codebase's env.name find it.
"""

import gymnasium as gym

gym.register(id="Heist-v0", entry_point="heist_env.env:HeistEnv")
