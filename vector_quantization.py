import numpy as np
from PIL import Image 
import os      
import math 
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
#************************* Compression code ***********************

def calculate_centroid(vectors):
    centroid = np.mean(vectors, axis=0)
    return centroid

def split_coodbook(codebook, to_split, e=0.5):
    new_codebook = []

    for i, centroid in enumerate(codebook):
        if i in to_split:
            first_centroid = centroid - e
            second_centroid = centroid + e

            new_codebook.append(first_centroid)
            new_codebook.append(second_centroid)
        else:
            new_codebook.append(centroid)

    return np.array(new_codebook)

def NearestCentroid(vectors, coodebook):
    centroid_idxs = []
    # for each vector find the nearest centroid
    for vector in vectors:
        destances = []
        for centroid in coodebook:
            distance = np.sum(np.abs(vector - centroid))
            destances.append(distance)

        N_centroid_idx = np.argmin(destances)
        centroid_idxs.append(N_centroid_idx)

    return np.array(centroid_idxs)


def update_coodbook(vectors, centroid_idxs, codebook):
    new_coodebook = codebook.copy()

    for i in range(len(codebook)):
        centroid_vectors = []

        for j in range(len(centroid_idxs)):
            if centroid_idxs[j] == i:
                centroid_vectors.append(vectors[j])

        centroid_vectors = np.array(centroid_vectors)

        if len(centroid_vectors) > 0:
            new_coodebook[i] = calculate_centroid(centroid_vectors)

    return new_coodebook


def generate_codebook_lbg(vectors, num_codewords, e=1.0, max_iterations=100):

    vectors = np.asarray(vectors, dtype=np.float64)

    if num_codewords < 1 or num_codewords > len(vectors):
        raise ValueError("Invalid number of codewords")

    codebook = np.array([calculate_centroid(vectors)])

    while len(codebook) < num_codewords:
        remaining = num_codewords - len(codebook)

        if remaining >= len(codebook):
            to_split = set(range(len(codebook)))
        else:
            idxs = NearestCentroid(vectors, codebook)
            counts = np.bincount(idxs, minlength=len(codebook))
            largest = np.argsort(counts)[::-1][:remaining]
            to_split = set(largest.tolist())

        codebook = split_coodbook(codebook, to_split, e) 
        old_idxs = None

        iterations = max_iterations if len(codebook) >= num_codewords else 1

        for _ in range(iterations): 
            idxs = NearestCentroid(vectors, codebook)

            if old_idxs is not None and np.array_equal(idxs, old_idxs):
                break

            codebook = update_coodbook(vectors, idxs, codebook)
            old_idxs = idxs.copy()

    return codebook

# Convert indices into a binary stream
def encode_indices(indices, codebook_size):
    bits_per_index = max(1, math.ceil(math.log2(codebook_size)))

    binary_string = ""

    for idx in indices:
        binary_string += format(idx, f'0{bits_per_index}b')

    padding = (8 - len(binary_string) % 8) % 8
    binary_string += '0' * padding

    binary_bytes = int(binary_string, 2).to_bytes(
        len(binary_string) // 8, byteorder='big'
    )

    return binary_bytes, padding


# Compress an image
def compress_image(image_path, block_h, block_w, num_codewords, grayscale=True,
                   codebook_path="codebook.bin", compressed_path="compressed.bin"):

    if block_h <= 0 or block_w <= 0:
        raise ValueError("Invalid block dimensions.")

    img = load_image(image_path, grayscale)
    padded_img, orig_shape = pad_image(img, block_h, block_w)
    vectors, padded_shape = image_to_vectors(padded_img, block_h, block_w)

    codebook = generate_codebook_lbg(vectors, num_codewords)

    codebook = np.clip(np.round(codebook), 0, 255)
    indices = NearestCentroid(vectors, codebook)

    channels = orig_shape[2] if len(orig_shape) == 3 else 1
    vector_size = block_h * block_w * channels

    header = b''

    for value in [block_h, block_w, orig_shape[0],
                  orig_shape[1], channels, num_codewords]:
        header += value.to_bytes(4, byteorder='little')

    with open(codebook_path, 'wb') as f:
        f.write(header)
        f.write(codebook.astype(np.uint8).tobytes())

    binary, _ = encode_indices(indices, num_codewords) 
    with open(compressed_path, 'wb') as f:
        f.write(binary)

    bits_per_index = max(1, int(np.ceil(np.log2(num_codewords))))
    original_bits = orig_shape[0] * orig_shape[1] * channels * 8
    codebook_bits = num_codewords * vector_size * 8
    labels_bits = len(vectors) * bits_per_index
    ratio = original_bits / (codebook_bits + labels_bits)

    actual_bits = (os.path.getsize(codebook_path) + os.path.getsize(compressed_path)) * 8

    reconstructed = unpad_image(
        vectors_to_image(codebook[indices], padded_shape, block_h, block_w),
        orig_shape
    )
    mse = np.mean((img - reconstructed.astype(np.float32)) ** 2)
    print("\n------ Compression Results ------")

    print("\nCodebook (index : codeword):")
    for i, cw in enumerate(codebook):
        print(f"  {i:>3} ({i:0{bits_per_index}b}) : {cw.astype(int).tolist()}")

    # print("\nBinary stream (label of each block):")
    # print("  ", " ".join(format(int(x), f'0{bits_per_index}b') for x in indices))

    print(f"\nOriginal size     : {original_bits} bits")
    print(f"Codebook size     : {codebook_bits} bits")
    print(f"Labels size       : {labels_bits} bits")
    print(f"Compression ratio : {ratio:.2f}:1")
    print(f"Mean Squared Error: {mse:.3f}")

    return ratio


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

def decompress_file(codebook_path="codebook.bin", compressed_path="compressed.bin",output_path="output.png"):   
    codebook_path = codebook_path or "codebook.bin"
    compressed_path = compressed_path or "compressed.bin"
    output_path = output_path or "output.png"

    with open(codebook_path, 'rb') as f:
        data = f.read()
    header = [int.from_bytes(data[i * 4:(i + 1) * 4], byteorder='little') for i in range(6)]
    block_h, block_w, orig_h, orig_w, channels, num_codewords = header
    vector_size = block_h * block_w * channels

    codebook = np.frombuffer(data[24:], dtype=np.uint8).reshape(num_codewords, vector_size)

    with open(compressed_path, 'rb') as f:
        binary_bytes = f.read()

    padded_h = math.ceil(orig_h / block_h) * block_h
    padded_w = math.ceil(orig_w / block_w) * block_w

    if channels == 1:
        orig_shape, padded_shape = (orig_h, orig_w), (padded_h, padded_w)
    else:
        orig_shape, padded_shape = (orig_h, orig_w, channels), (padded_h, padded_w, channels)

    image = decompress_image(codebook, binary_bytes, 0, orig_shape,padded_shape, block_h, block_w)
    save_decompressed_image(image, output_path)

    return image

#************************* Main ***********************
def main():
    while True:

        print("\n===== Vector Quantization =====")
        print("1. Compress")
        print("2. Decompress")
        print("3. Exit")

        choice = input("Choose an option: ")

        try:
            if choice == "1":

                image_path = input("Image path: ")
                block_h = int(input("Block height: "))
                block_w = int(input("Block width: "))
                num_codewords = int(input("Number of codewords: "))
                color = input("Color image? (y/n): ").strip().lower() == 'y'

                codebook_path = input(
                    "Codebook filename (default codebook.bin): "
                ).strip() or "codebook.bin"

                compressed_path = input(
                    "Compressed filename (default compressed.bin): "
                ).strip() or "compressed.bin"

                compress_image(
                    image_path,
                    block_h,
                    block_w,
                    num_codewords,
                    grayscale=not color,
                    codebook_path=codebook_path,
                    compressed_path=compressed_path
                )

                print(f"Compressed! Saved {codebook_path} and {compressed_path}")

            elif choice == "2":

                codebook_path = input(
                    "Codebook file (default codebook.bin): "
                ).strip() or "codebook.bin"

                compressed_path = input(
                    "Compressed file (default compressed.bin): "
                ).strip() or "compressed.bin"

                output_path = input(
                    "Output image path (default output.png): "
                ).strip() or "output.png"

                decompress_file(
                    codebook_path,
                    compressed_path,
                    output_path
                )

            elif choice == "3":
                print("Goodbye!")
                break

            else:
                print("Invalid choice!")

        except Exception as e:
            print(f"Error: {e}")


if __name__ == "__main__":
    main()
