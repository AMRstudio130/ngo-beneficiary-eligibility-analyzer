from .dataset_generator import generate_csv
from .ml_model import train_models

if __name__ == '__main__':
    path = generate_csv()
    print('Dataset generated:', path)
    res = train_models(path)
    print('Training completed:', res)
