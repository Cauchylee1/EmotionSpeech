from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import numpy as np
matrix=np.array([[0.8,0.03,0.06,0.11],[0.05,0.73,0.05,0.18],[0.09,0.01,0.79,0.11],[0.2,0.06,0.14,0.6]])
print(matrix)
plt.imshow(matrix, cmap='Blues')
plt.title("confusion_matrix")
label_name = ['hap', 'sad', 'ang', 'neu']
plt.xlabel("Predicted label")
plt.ylabel("True label")
plt.yticks(range(label_name.__len__()), label_name)
plt.xticks(range(label_name.__len__()), label_name, rotation=45)
plt.tight_layout()
plt.colorbar()
for i in range(label_name.__len__()):
    for j in range(label_name.__len__()):
        color = (1, 0, 1) if i == j else (0, 0, 0)
        value = float(format('%.2f' % matrix[j, i]))
        plt.text(i, j, value, verticalalignment='center', horizontalalignment='center', color=color)

plt.show()