"""SIM-01 laptop-only 3D simulation (PyBullet). Never imported by the main program or on Jetson.

model.py: config + APPROXIMATE_MODEL URDF + object/zone specs (no PyBullet needed).
world.py: PyBullet scene (imports pybullet; only loaded by simulate_3d.py / sim tests).
"""
