# Knowledge Distillation for Human Action Anticipation
The implementation of attentional distillation loss between a anticipation feature maps (student) and recognition feature maps (teacher) for human action anticipation (*[paper](https://arxiv.org/pdf/1904.04868)*)

For a visualized example, run the following command:

```
python main.py
```

The outputs should yield near-zero loss values.

![visualisation](images/student_features.png)

![visualisation](images/teacher_features.png)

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
