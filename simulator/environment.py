class FishingEnvironment:

 def __init__ (self):
    self.fish_position = 0.5
    self.fish_velocity = 0.0

    self.bar_position = 0.5
    self.bar_velocity = 0.0
    self.bar_width = 0.3

    self.catch_progress = 0.0
    self.perfect_catch = True

    self.catch_completed = False
    self.catch_failed = False
    self.total_steps = 0