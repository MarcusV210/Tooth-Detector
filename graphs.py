import matplotlib.pyplot as plt 
import pandas as pd

df = pd.read_csv('runs/detect/tooth_detector_small/results.csv')

plt.figure(figsize=(6, 6))
plt.plot(df['train/box_loss'], label = 'Box Loss')
plt.plot(df['train/cls_loss'], label = 'Class Loss')
plt.plot(df['train/dfl_loss'], label = 'DFL Loss')
plt.grid()
plt.legend()
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.title('Loss w.r.t Epochs')
plt.savefig('LossCurves.png', bbox_inches='tight', dpi=400)
plt.show()