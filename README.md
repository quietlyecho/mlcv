# MLCV

`mlcv` stands for Machine Learning Concept Visualizer. It provides tools for
users to generate animated visualizations which aim to help users
understand concepts in the field of machine learning (ML).

# Usage

Install with pipx, then run a concept:

```sh
pipx install git+https://github.com/quietlyecho/mlcv.git
mlcv --help          # list concepts
mlcv gd              # gradient descent
mlcv logreg          # logistic regression
mlcv gd --help       # its options
```

# Motivation

ML has become quite important, and it will remain so in the 
forseeable future. This is true even before Neural Network or Deep Learning
took the world over by storm.

ML has deep engineering roots. This means that many concepts can be visualized
and this concrete visualization helps ML practitioners and students grasp the
ideas more effectively. 

This project is motivated by my own studying experience. I often visualize
concepts with pen and paper to help with understanding. Now I would like to
turn those drawings on paper into a Python package. This should be of some
value to a group of people who also understand concepts more effectively with
concrete visualizations.

# Tools for Visualization

Animated visualizations are built with `pygame-ce`.

# Covered Concepts

ML here is broadly defined, that is, any related concepts would be included
even if some people think they aren't strictly about ML (e.g., hypothesis 
testing). The rationale is that many statistics, probability, and
software engineering concepts are so closely related to ML in practice that it
adds no real benefits to anyone by excluding those concepts. In fact, a
pragmatic ML practitioner should probably try to become a Jack of all trades.
