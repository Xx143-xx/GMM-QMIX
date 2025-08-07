# config.py

# Configurations for the environment
map_config = {
    "map_size": [64, 64]  # Defines a 64x64 grid map
}

loading_config = {
    "spotting_time": 5,
    "loading_time": 10,
}

unloading_config = {
    "backing_time": 4,
    "tipping_time": 15,
}

loadings = [(10, 10)]  # Loading point positions
unloadings = [(30, 30)]  # Unloading point positions

# Define the number of agents
num_agents = 4  # Adjust this to match your `train.py`

# Define starting positions for the agents
start_positions = [
    (5, 5),
    (6, 5),
    (5, 6),
    (6, 6)  # Ensure there are as many positions as `num_agents`
]

# Define terrain types (optional)
terrain = [
    {"position": (15, 15), "type": "mud"},
    {"position": (25, 25), "type": "hill"}
]

# Define obstacles (optional)
obstacles = [
    (12, 12),
    (13, 13),
    (14, 14)
]

# Define sensing range (optional)
sensing_range = 3

config = {
    "map_config": {"map_size": [64, 64]},
    "loading_config": {"spotting_time": 5, "loading_time": 10},
    "unloading_config": {"backing_time": 4, "tipping_time": 15},
    "loadings": [(10, 10), (20, 20)],  # 3个装货点
    "unloadings": [(40, 40), (50, 50)],  # 3个卸货点
    "start_positions": [(5, 5), (6, 6), (7, 7), (8, 8), (9, 9),
                        (10, 10), (11, 11), (12, 12), (13, 13), (14, 14)],  # 10辆卡车
    "terrain": [{"position": (15, 15), "type": "mud"}, {"position": (25, 25), "type": "hill"}],
    "obstacles": [(12, 12), (13, 13), (14, 14)],
    "sensing_range": 3
}



