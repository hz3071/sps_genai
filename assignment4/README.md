# APAN 5560 Assignment 4

## Docker

```sh
docker build -t apan5560-assignment4 .
docker run --rm -p 8000:8000 apan5560-assignment4
```

## PNG

```sh
curl -f http://localhost:8000/generate -o gan.png
curl -f http://localhost:8000/generate/diffusion -o diffusion.png
curl -f http://localhost:8000/generate/energy -o energy.png
```

## CIFAR-10

```sh
python train.py diffusion --epochs 4
python train.py energy --epochs 5
```
