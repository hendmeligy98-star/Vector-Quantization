import numpy as np
from PIL import Image
#************************* Image Handling ***********************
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

#************************* Decompression code ***********************

# 1. Decode Binary Bytes into Indices
def decode_indices(binary_bytes, codebook_size, num_blocks):

    # Calculate number of bits needed for each index
    bits_per_index = max(1, int(np.ceil(np.log2(codebook_size))))

    # Convert bytes into uint8 array
    if isinstance(binary_bytes, (bytes, bytearray, memoryview)):
        byte_array = np.frombuffer(binary_bytes, dtype=np.uint8)
    else:
        byte_array = np.asarray(binary_bytes, dtype=np.uint8).reshape(-1)

    # Convert bytes into bits
    bits = np.unpackbits(byte_array, bitorder='big')

    # Calculate required number of bits
    required_bits = num_blocks * bits_per_index

    if len(bits) < required_bits:
        raise ValueError("Not enough binary data to decode indices.")

    # Remove extra padding bits at the end
    bits = bits[:required_bits]

    # Group bits for each index
    bits = bits.reshape(num_blocks, bits_per_index)

    # Convert binary groups into decimal indices
    weights = 2 ** np.arange(bits_per_index - 1, -1, -1)

    indices = bits @ weights

    # Validate indices
    if np.any(indices >= codebook_size):
        raise ValueError("Invalid codebook index found.")

    return indices.astype(np.int32)


# 2. Convert Vectors Back to Image
def vectors_to_image(vectors, padded_shape, block_h, block_w):

    reconstructed_padded = np.zeros(
        padded_shape,
        dtype=np.float32
    )

    h, w = padded_shape[:2]

    channels = padded_shape[2] if len(padded_shape) == 3 else None

    idx = 0

    for i in range(0, h, block_h):
        for j in range(0, w, block_w):

            if channels is not None:
                block = vectors[idx].reshape(
                    block_h, block_w, channels
                )
            else:
                block = vectors[idx].reshape(
                    block_h, block_w
                )

            reconstructed_padded[
                i:i + block_h,
                j:j + block_w
            ] = block

            idx += 1

    return reconstructed_padded


# 3. Remove Padding
def unpad_image(padded_img, orig_shape):

    orig_h, orig_w = orig_shape[:2]

    if len(orig_shape) == 2:
        unpadded = padded_img[:orig_h, :orig_w]
    else:
        unpadded = padded_img[:orig_h, :orig_w, :]

    return np.clip(unpadded, 0, 255).astype(np.uint8)


# 4. Main Decompression Function
def decompress_image(
    codebook,
    binary_bytes,
    padding,
    orig_shape,
    padded_shape,
    block_h,
    block_w
):

    codebook = np.asarray(codebook, dtype=np.float32)

    # Validate codebook
    if codebook.ndim != 2 or len(codebook) == 0:
        raise ValueError("Invalid codebook.")

    if block_h <= 0 or block_w <= 0:
        raise ValueError("Invalid block dimensions.")

    h, w = padded_shape[:2]

    # Calculate vector size
    if len(padded_shape) == 2:
        vector_size = block_h * block_w
    elif len(padded_shape) == 3:
        vector_size = block_h * block_w * padded_shape[2]
    else:
        raise ValueError("Invalid padded shape.")

    if codebook.shape[1] != vector_size:
        raise ValueError("Codebook vector size mismatch.")

    # Calculate number of blocks
    num_blocks = (h // block_h) * (w // block_w)

    if h % block_h != 0 or w % block_w != 0:
        raise ValueError("Padded image dimensions are invalid.")

    # Step 1: Decode binary bytes into indices
    indices = decode_indices(
        binary_bytes,
        len(codebook),
        num_blocks
    )

    # Step 2: Retrieve vectors from codebook
    reconstructed_vectors = codebook[indices]

    # Step 3: Reconstruct padded image
    reconstructed_padded = vectors_to_image(
        reconstructed_vectors,
        padded_shape,
        block_h,
        block_w
    )

    # Step 4: Remove padding
    reconstructed_image = unpad_image(
        reconstructed_padded,
        orig_shape
    )

    return reconstructed_image


# 5. Save Reconstructed Image
def save_decompressed_image(image, output_path):

    img = Image.fromarray(image)
    img.save(output_path)

    print("Decompression completed successfully!")
    print("Image saved at:", output_path)



