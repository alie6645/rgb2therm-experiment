from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import cv2
from ExperimentData import ExperimentDataset

data = ExperimentDataset(
"olddata\\dataset_1-6-2024\\class2",
"olddata\\dataset_1-6-2024\\class1"
)

loader = DataLoader(data, batch_size=10, shuffle=True)

rgb, therm = next(iter(loader))
rgb = rgb.squeeze()
therm = therm.squeeze()
cv2.imshow("test", rgb[0][0].numpy())
cv2.waitKey(0)
