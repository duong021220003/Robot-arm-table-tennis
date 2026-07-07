# import pandas as pd
# import matplotlib.pyplot as plt
# df1 = pd.read_csv("sac_curriculum_20260408_132940.csv")
# plt.figure()
# plt.plot(df1["Step"], df1["Value"], linewidth=2)
# plt.xlabel("Step")
# plt.ylabel("Reward")
# plt.title("Training Rewards Over Time")
# plt.grid()
# plt.show()
import pandas as pd
import matplotlib.pyplot as plt

files = [
    ("reward.csv", "Training Rewards Over Time", "Reward"),
    ("actor.csv", "Actor Loss", "Loss"),
    ("alpha.csv", "Alpha Loss", "Loss"),
    ("critic.csv", "Critic Loss", "Loss")
]

for file_name, title, ylabel in files:

    df = pd.read_csv(file_name)

    plt.figure(figsize=(8,5))
    plt.plot(df["Step"], df["Value"], linewidth=2)

    plt.xlabel("Step")
    plt.ylabel(ylabel)
    plt.title(title)

    plt.grid(True)
    plt.tight_layout()
    plt.show()