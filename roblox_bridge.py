"""Run the experimental screen bridge: python roblox_bridge.py --help."""
import argparse

from simulator.roblox_bridge import add_arguments, run

parser = argparse.ArgumentParser(description="Experimental screen-based bridge for Roblox Fisch")
add_arguments(parser)
run(parser.parse_args())
