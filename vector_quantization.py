import numpy as np
from PIL import Image
def load_image(image_path, grayscale=True):
  img = Image.open(image_path)
  if grayscale:
    img = img.convert('L')  
  else:
    img = img.convert('RGB') 
  return np.array(img, dtype=np.float32)

def pad_image(img_array, block_h, block_w):
  orig_shape = img_array.shape
  h, w = orig_shape[:2]
  pad_h = (block_h - (h % block_h)) % block_h
  pad_w = (block_w - (w % block_w)) % block_w
  if img_array.ndim == 2:  
    padded_img = np.pad(img_array, ((0, pad_h), (0, pad_w)), mode='edge')
  else:  
    padded_img = np.pad(
        img_array, ((0, pad_h), (0, pad_w), (0, 0)), mode='edge'
    )

  return padded_img, orig_shape

def image_to_vectors(padded_img, block_h, block_w):
  padded_shape = padded_img.shape
  h, w = padded_shape[:2]
  vectors = []
  for i in range(0, h, block_h):
    for j in range(0, w, block_w):
      block = padded_img[i : i + block_h, j : j + block_w]
      vectors.append(block.flatten())  
  return np.array(vectors), padded_shape

def vectors_to_image(vectors, padded_shape, block_h, block_w):
  reconstructed_padded = np.zeros(padded_shape, dtype=np.float32)
  h, w = padded_shape[:2]
  channels = padded_shape[2] if len(padded_shape) == 3 else None
  idx = 0
  for i in range(0, h, block_h):
    for j in range(0, w, block_w):
      if channels:
        block = vectors[idx].reshape((block_h, block_w, channels))
      else:
        block = vectors[idx].reshape((block_h, block_w))

      reconstructed_padded[i : i + block_h, j : j + block_w] = block
      idx += 1

  return reconstructed_padded

def unpad_image(padded_img, orig_shape):
  orig_h, orig_w = orig_shape[:2]
  if len(orig_shape) == 2:
    unpadded = padded_img[:orig_h, :orig_w]
  else:
    unpadded = padded_img[:orig_h, :orig_w, :]

  return np.clip(unpadded, 0, 255).astype(np.uint8)
