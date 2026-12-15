# Knowledge Distillation for Human Action Anticipation
<div align="center">
  
*[Project page](https://tqvinhcs.github.io/web/ActionAnt/)* | *[paper](https://arxiv.org/pdf/1904.04868)*

</div>

The implementation of attentional distillation loss between a anticipation feature maps (student) and recognition feature maps (teacher) for human action anticipation.

## Usage
Example usage:

```
# Batch=4, Channels=512, Temporal=4, Height=7, Width=7 (e.g., I3D MaxPool3d_4a_3x3)
student_features = torch.randn(4, 512, 4, 7, 7, requires_grad=True)
teacher_features = torch.randn(4, 512, 4, 7, 7)

criterion = AttentionalDistillationLoss()
loss = criterion(student_features, teacher_features)
loss.backward()
```

## Visualization

- For a visualized example on 3D feature maps, run the following command:

```
python main.py
```

- The outputs should yield near-zero loss values.

![visualisation](images/student_features.png)

![visualisation](images/teacher_features.png)


- For a visualized example on 1D temporal feature maps, run the following command:

```
python main_1d.py
```

![visualisation](images/1d_distilled_features.png)

<div align="center">
  
Original feature maps for student (top) and teacher (bottom)

</div>



![visualisation](images/1d_alignedA_features.png)

<div align="center">
  
Aligned features on student

</div>



![visualisation](images/1d_alignedR_features.png)

<div align="center">
  
Aligned features on teacher

</div>

### References

If you find this code useful or use the extracted features, please consider citing:

```
@inproceedings{Tran-et-al-ICIP21,
  author    = {Tran, Vinh and Wang, Yang and Zhang, Zekun and and Hoai, Minh},
  booktitle = {IEEE International Conference on Image Processing (ICIP)},
  title     = {Knowledge Distillation for Human Action Anticipation},
  month     = {October},
  date      = {2021},
}
```
