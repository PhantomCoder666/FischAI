from simulator.environment import FishingEnvironment

env = FishingEnvironment()

print("FischAI simulator started")
print("Fish position:", env.fish_position)
print("Bar position:", env.bar_position)
print("Bar width:", env.bar_width)
print("Catch progress:", env.catch_progress)