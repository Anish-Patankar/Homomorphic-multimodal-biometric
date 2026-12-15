import os
import json
import time
import argparse

from pathlib import Path
from itertools import combinations
from tqdm import tqdm

from pkpekeygen import kPkeKeyGen
from pkpeencrypt import kPkeEncrypt
from pkpedecrypt import kPkeDecrypt
from aheeval import aheeval


CHUNK_SIZE = 32

def calculate_biometric_metrics(genuine_results, imposter_results):

        genuine_distances = [
            result["hamming_distance"]
            for result in genuine_results
        ]

        imposter_distances = [
            result["hamming_distance"]
            for result in imposter_results
        ]

        if not genuine_distances or not imposter_distances:
            raise ValueError(
                "Both genuine and imposter results are required."
            )

        # All possible empirical operating thresholds
        thresholds = sorted(
            set(genuine_distances + imposter_distances)
        )

        # Include the threshold below all possible distances
        thresholds = [-1] + thresholds

        operating_points = []

        for threshold in thresholds:

            # Genuine pairs rejected
            false_rejections = sum(
                distance > threshold
                for distance in genuine_distances
            )

            # Imposter pairs accepted
            false_acceptances = sum(
                distance <= threshold
                for distance in imposter_distances
            )

            far = (
                false_acceptances / len(imposter_distances)
            ) * 100

            frr = (
                false_rejections / len(genuine_distances)
            ) * 100

            operating_points.append({

                "threshold": threshold,

                "FAR": far,

                "FRR": frr,

                "false_acceptances": false_acceptances,

                "false_rejections": false_rejections,

                "genuine_pairs": len(genuine_distances),

                "imposter_pairs": len(imposter_distances)

            })

        # --------------------------------------------------------
        # 1. Minimum EER operating point
        # --------------------------------------------------------

        eer_point = min(
            operating_points,
            key=lambda point: abs(point["FAR"] - point["FRR"])
        )

        eer = (
            eer_point["FAR"] + eer_point["FRR"]
        ) / 2

        eer_result = {

            "threshold": eer_point["threshold"],

            "FAR": eer_point["FAR"],

            "FRR": eer_point["FRR"],

            "EER": eer,

            "difference": abs(
                eer_point["FAR"] - eer_point["FRR"]
            )

        }

        # --------------------------------------------------------
        # 2. FRR at specified FAR
        # --------------------------------------------------------

        def find_frr_at_far(target_far):

            valid_points = [
                point
                for point in operating_points
                if point["FAR"] <= target_far
            ]

            if not valid_points:
                return None

            # Largest threshold satisfying FAR constraint
            # gives the lowest achievable FRR.
            best_point = max(
                valid_points,
                key=lambda point: point["threshold"]
            )

            return {

                "target_FAR": target_far,

                "threshold": best_point["threshold"],

                "actual_FAR": best_point["FAR"],

                "FRR": best_point["FRR"],

                "false_acceptances": best_point["false_acceptances"],

                "false_rejections": best_point["false_rejections"]

            }

        frr_at_01_far = find_frr_at_far(0.1)

        frr_at_001_far = find_frr_at_far(0.01)

        # --------------------------------------------------------
        # 3. Return all metrics
        # --------------------------------------------------------

        return {

            "minimum_EER": eer_result,

            "FRR_at_0.1_percent_FAR": frr_at_01_far,

            "FRR_at_0.01_percent_FAR": frr_at_001_far,

            "total_genuine_pairs": len(genuine_distances),

            "total_imposter_pairs": len(imposter_distances)

        }

# ============================================================
# 1. DATASET LOADING
# ============================================================

def load_dataset(dataset_path):

    dataset = {}

    files = [
        (folder, file)
        for folder in Path(dataset_path).iterdir()
        if folder.is_dir()
        for file in folder.glob("*.json")
    ]

    for folder, file in tqdm(
        files,
        desc="Loading dataset",
        unit="file"
    ):

        with open(file, "r") as f:
            data = json.load(f)

        bits = data["feature_vector_binary"].strip()

        if not bits or any(bit not in "01" for bit in bits):
            raise ValueError(f"Invalid feature vector: {file}")

        dataset[(folder.name, file.name)] = bits

    if not dataset:
        raise ValueError("No feature vectors found.")

    return dataset


# ============================================================
# 2. FEATURE VECTOR PREPROCESSING
# ============================================================

def pad_feature_vectors(dataset):

    max_length = max(map(len, dataset.values()))

    padded_length = ((max_length + 255) // 256) * 256

    padded_dataset = {
        key: bits.ljust(padded_length, "0")
        for key, bits in dataset.items()
    }

    return padded_dataset, padded_length


def bits_to_bytes(bits):

    if len(bits) % 8 != 0:
        raise ValueError("Bit length must be divisible by 8.")

    return bytes(
        int(bits[i:i + 8], 2)
        for i in range(0, len(bits), 8)
    )


# ============================================================
# 3. KEY GENERATION
# ============================================================

def generate_keys():

    keys = kPkeKeyGen(os.urandom(32))

    pk, sk = keys[0], keys[1]

    return pk, sk


# ============================================================
# 4. FEATURE VECTOR ENCRYPTION
# ============================================================

def encrypt_feature_vector(bits, pk):

    ciphertexts = []

    plaintext = bits_to_bytes(bits)

    for i in range(0, len(plaintext), CHUNK_SIZE):

        chunk = plaintext[i:i + CHUNK_SIZE]

        ciphertext = kPkeEncrypt(
            pk,
            chunk,
            os.urandom(32)
        )

        ciphertexts.append(ciphertext)

    return ciphertexts


def encrypt_dataset(dataset, pk):

    encrypted_dataset = {}

    for key, bits in tqdm(
        dataset.items(),
        total=len(dataset),
        desc="Encrypting vectors",
        unit="vector"
    ):

        encrypted_dataset[key] = encrypt_feature_vector(
            bits,
            pk
        )

    return encrypted_dataset


# ============================================================
# 5. GENUINE PAIR GENERATION
# ============================================================

def generate_genuine_pairs(encrypted_dataset):

    subject_files = {}

    for (subject, filename), ciphertexts in encrypted_dataset.items():

        subject_files.setdefault(subject, []).append(
            (filename, ciphertexts)
        )

    genuine_pairs = []

    for subject, files in subject_files.items():

        for (file1, ct1), (file2, ct2) in combinations(files, 2):

            genuine_pairs.append(
                (subject, file1, file2, ct1, ct2)
            )

    return genuine_pairs


# ============================================================
# 6. IMPOSTER PAIR GENERATION
# ============================================================

def generate_imposter_pairs(encrypted_dataset):

    subject_files = {}

    for (subject, filename), ciphertexts in encrypted_dataset.items():

        subject_files.setdefault(subject, []).append(
            (filename, ciphertexts)
        )

    subjects = list(subject_files.keys())

    imposter_pairs = []

    for subject1, subject2 in combinations(subjects, 2):

        for file1, ct1 in subject_files[subject1]:

            for file2, ct2 in subject_files[subject2]:

                imposter_pairs.append(
                    (subject1, file1, subject2, file2, ct1, ct2)
                )

    return imposter_pairs


# ============================================================
# 7. HOMOMORPHIC XOR
# ============================================================

def homomorphic_xor(ct1, ct2):

    if len(ct1) != len(ct2):
        raise ValueError("Ciphertext chunk counts do not match.")

    return [
        aheeval(c1, c2)
        for c1, c2 in zip(ct1, ct2)
    ]


# ============================================================
# 8. DECRYPTION AND HAMMING DISTANCE
# ============================================================

def decrypt_hamming_distance(xor_ciphertexts, sk):

    distance = 0

    for xor_ct in xor_ciphertexts:

        xor_plaintext = kPkeDecrypt(sk, xor_ct)

        distance += sum(
            byte.bit_count()
            for byte in xor_plaintext
        )

    return distance


# ============================================================
# 9. GENUINE PAIR EVALUATION
# ============================================================

def evaluate_genuine_pair(pair, sk):

    subject, file1, file2, ct1, ct2 = pair

    start = time.perf_counter()

    xor_ciphertexts = homomorphic_xor(ct1, ct2)

    evaluation_time = time.perf_counter() - start

    start = time.perf_counter()

    distance = decrypt_hamming_distance(
        xor_ciphertexts,
        sk
    )

    decryption_time = time.perf_counter() - start

    result = {
        "subject": subject,
        "file1": file1,
        "file2": file2,
        "hamming_distance": distance
    }

    return result, evaluation_time, decryption_time


def evaluate_all_genuine_pairs(pairs, sk):

    results = []

    evaluation_time = 0.0
    decryption_time = 0.0

    for pair in tqdm(
        pairs,
        total=len(pairs),
        desc="Evaluating genuine pairs",
        unit="pair"
    ):

        result, eval_time, decrypt_time = evaluate_genuine_pair(
            pair,
            sk
        )

        results.append(result)

        evaluation_time += eval_time
        decryption_time += decrypt_time

    return results, evaluation_time, decryption_time


# ============================================================
# 10. IMPOSTER PAIR EVALUATION
# ============================================================

def evaluate_imposter_pair(pair, sk):

    subject1, file1, subject2, file2, ct1, ct2 = pair

    start = time.perf_counter()

    xor_ciphertexts = homomorphic_xor(ct1, ct2)

    evaluation_time = time.perf_counter() - start

    start = time.perf_counter()

    distance = decrypt_hamming_distance(
        xor_ciphertexts,
        sk
    )

    decryption_time = time.perf_counter() - start

    result = {
        "subject1": subject1,
        "file1": file1,
        "subject2": subject2,
        "file2": file2,
        "hamming_distance": distance
    }

    return result, evaluation_time, decryption_time


def evaluate_all_imposter_pairs(pairs, sk):

    results = []

    evaluation_time = 0.0
    decryption_time = 0.0

    for pair in tqdm(
        pairs,
        total=len(pairs),
        desc="Evaluating imposter pairs",
        unit="pair"
    ):

        result, eval_time, decrypt_time = evaluate_imposter_pair(
            pair,
            sk
        )

        results.append(result)

        evaluation_time += eval_time
        decryption_time += decrypt_time

    return results, evaluation_time, decryption_time


# ============================================================
# 11. SAVE EXPERIMENT RESULTS
# ============================================================


def save_experiment(
    output_file,
    genuine_results,
    imposter_results,
    statistics,
    biometric_metrics
):

    experiment = {

        "statistics": statistics,

        "biometric_metrics": biometric_metrics,

        "genuine_results": genuine_results,

        "imposter_results": imposter_results,

        "combined_results": [
            *[
                {"pair_type": "genuine", **result}
                for result in genuine_results
            ],
            *[
                {"pair_type": "imposter", **result}
                for result in imposter_results
            ]
        ]

    }

    with open(output_file, "w") as f:

        json.dump(experiment, f, indent=4)



# ============================================================
# 12. PRINT PERFORMANCE STATISTICS
# ============================================================

def print_statistics(statistics):

    print("\n" + "=" * 60)
    print("              PERFORMANCE STATISTICS")
    print("=" * 60)

    print("\nGENERAL STATISTICS")

    print(f"Dataset loading          : {statistics['load_time']:.4f} sec")
    print(f"Key generation           : {statistics['keygen_time']:.4f} sec")
    print(f"Encryption               : {statistics['encryption_time']:.4f} sec")
    print(f"Total execution          : {statistics['total_time']:.4f} sec")

    print("\nGENUINE PAIR STATISTICS")

    print(f"Genuine pairs             : {statistics['genuine_pairs']}")
    print(f"Genuine XOR evaluation    : {statistics['genuine_eval_time']:.4f} sec")
    print(f"Genuine decryption        : {statistics['genuine_decrypt_time']:.4f} sec")
    print(f"Genuine total time        : {statistics['genuine_total_time']:.4f} sec")

    if statistics["genuine_pairs"]:

        print(
            f"Average genuine pair time : "
            f"{statistics['genuine_total_time'] / statistics['genuine_pairs']:.4f} sec"
        )

    print("\nIMPOSTER PAIR STATISTICS")

    print(f"Imposter pairs            : {statistics['imposter_pairs']}")
    print(f"Imposter XOR evaluation   : {statistics['imposter_eval_time']:.4f} sec")
    print(f"Imposter decryption       : {statistics['imposter_decrypt_time']:.4f} sec")
    print(f"Imposter total time       : {statistics['imposter_total_time']:.4f} sec")

    if statistics["imposter_pairs"]:

        print(
            f"Average imposter pair time: "
            f"{statistics['imposter_total_time'] / statistics['imposter_pairs']:.4f} sec"
        )

    print("\nDATASET INFORMATION")

    print(f"Feature vectors           : {statistics['feature_vectors']}")
    print(f"Feature vector length     : {statistics['padded_length']} bits")
    print(f"Chunks per vector         : {statistics['chunks_per_vector']}")

    print("\nOVERALL EVALUATION")

    print(f"Total pairs               : {statistics['total_pairs']}")
    print(f"Total XOR evaluation      : {statistics['total_eval_time']:.4f} sec")
    print(f"Total decryption          : {statistics['total_decrypt_time']:.4f} sec")
    print(f"Total evaluation time     : {statistics['total_evaluation_time']:.4f} sec")

    print("=" * 60)

# ============================================================
    # 12. PRINT BIOMETRIC METRICS
    # ============================================================


def print_biometric_metrics(metrics):

    print("\n" + "=" * 65)
    print("       BIOMETRIC VERIFICATION RESULTS")
    print("=" * 65)

    # 1. EER
    print("\n1. MINIMUM EQUAL ERROR RATE (EER)")

    eer = metrics["minimum_EER"]

    print(f"Threshold       : {eer['threshold']}")
    print(f"FAR             : {eer['FAR']:.6f}%")
    print(f"FRR             : {eer['FRR']:.6f}%")
    print(f"Minimum EER     : {eer['EER']:.6f}%")
    print(f"FAR-FRR gap     : {eer['difference']:.6f}%")

    # 2. FRR at 0.1% FAR
    print("\n2. FRR AT 0.1% FAR")

    result = metrics["FRR_at_0.1_percent_FAR"]

    if result is not None:
        print(f"Target FAR      : {result['target_FAR']:.4f}%")
        print(f"Threshold       : {result['threshold']}")
        print(f"Actual FAR      : {result['actual_FAR']:.6f}%")
        print(f"FRR             : {result['FRR']:.6f}%")
    else:
        print("No valid operating point found.")

    # 3. FRR at 0.01% FAR
    print("\n3. FRR AT 0.01% FAR")

    result = metrics["FRR_at_0.01_percent_FAR"]

    if result is not None:
        print(f"Target FAR      : {result['target_FAR']:.4f}%")
        print(f"Threshold       : {result['threshold']}")
        print(f"Actual FAR      : {result['actual_FAR']:.6f}%")
        print(f"FRR             : {result['FRR']:.6f}%")
    else:
        print("No valid operating point found.")

    # 4. Dataset information
    print("\nDATASET INFORMATION")

    print(f"Genuine pairs   : {metrics['total_genuine_pairs']}")
    print(f"Imposter pairs  : {metrics['total_imposter_pairs']}")

    print("=" * 65)

# ============================================================
# 13. MAIN PIPELINE
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Face Kyber AHE - Genuine and Imposter Evaluation"
    )

    parser.add_argument(
        "--face-dir",
        required=True
    )

    parser.add_argument(
        "--max-genuine",
        type=int,
        default=None,
        help="Maximum number of genuine pairs to evaluate"
    )

    parser.add_argument(
        "--max-imposters",
        type=int,
        default=None,
        help="Maximum number of imposter pairs to evaluate"
    )

    args = parser.parse_args()

    total_start = time.perf_counter()

    dataset_path = Path(args.face_dir)

    if not dataset_path.is_dir():
        raise SystemExit(f"Dataset not found: {dataset_path}")

    # 1. Load dataset

    print("\n1. Loading dataset...")

    start = time.perf_counter()

    dataset = load_dataset(dataset_path)

    load_time = time.perf_counter() - start

    print(f"Loaded feature vectors: {len(dataset)}")

    # 2. Preprocessing

    print("\n2. Preprocessing feature vectors...")

    dataset, padded_length = pad_feature_vectors(dataset)

    # 3. Key generation

    print("\n3. Generating keys...")

    start = time.perf_counter()

    pk, sk = generate_keys()

    keygen_time = time.perf_counter() - start

    # 4. Encryption

    print("\n4. Encrypting feature vectors...")

    start = time.perf_counter()

    encrypted_dataset = encrypt_dataset(dataset, pk)

    encryption_time = time.perf_counter() - start

    # 5. Genuine pair generation

        
    # ============================================================
    # 5. GENUINE PAIR GENERATION
    # ============================================================

    print("\n5. Generating genuine pairs...")

    genuine_pairs = generate_genuine_pairs(encrypted_dataset)

    print(f"Total available genuine pairs: {len(genuine_pairs)}")


    # ============================================================
    # 6. IMPOSTER PAIR GENERATION
    # ============================================================

    print("\n6. Generating imposter pairs...")

    imposter_pairs = generate_imposter_pairs(encrypted_dataset)

    print(f"Total available imposter pairs: {len(imposter_pairs)}")


    # ============================================================
    # 7. APPLY PAIR LIMITS
    # ============================================================

    if args.max_genuine is not None:

        if args.max_genuine < 0:
            raise SystemExit("--max-genuine cannot be negative.")

        genuine_pairs = genuine_pairs[:args.max_genuine]


    if args.max_imposters is not None:

        if args.max_imposters < 0:
            raise SystemExit("--max-imposters cannot be negative.")

        imposter_pairs = imposter_pairs[:args.max_imposters]


    print(f"\nGenuine pairs selected : {len(genuine_pairs)}")
    print(f"Imposter pairs selected: {len(imposter_pairs)}")


    # Validate selected pairs

    if not genuine_pairs:
        raise SystemExit("No genuine pairs selected.")

    if not imposter_pairs:
        raise SystemExit("No imposter pairs selected.")

    # 7. Genuine pair evaluation

    
    # 8. Imposter pair evaluation

    
    # 7. Genuine pair evaluation

    print("\n7. Evaluating genuine pairs...")

    (
        genuine_results,
        genuine_eval_time,
        genuine_decrypt_time
    ) = evaluate_all_genuine_pairs(
        genuine_pairs,
        sk
    )

    genuine_total_time = (
        genuine_eval_time + genuine_decrypt_time
    )


    # 8. Imposter pair evaluation

    print("\n8. Evaluating imposter pairs...")

    (
        imposter_results,
        imposter_eval_time,
        imposter_decrypt_time
    ) = evaluate_all_imposter_pairs(
        imposter_pairs,
        sk
    )

    imposter_total_time = (
        imposter_eval_time + imposter_decrypt_time
    )



    # 9. Overall statistics

    total_eval_time = (
        genuine_eval_time + imposter_eval_time
    )

    total_decrypt_time = (
        genuine_decrypt_time + imposter_decrypt_time
    )

    total_pairs = (
        len(genuine_pairs) + len(imposter_pairs)
    )

    total_evaluation_time = (
        total_eval_time + total_decrypt_time
    )

    print("\nCalculating biometric verification metrics...")

    biometric_metrics = calculate_biometric_metrics(
        genuine_results,
        imposter_results
    )

    # Print biometric metrics

    print_biometric_metrics(biometric_metrics)

    total_time = time.perf_counter() - total_start

    statistics = {

            "load_time": load_time,

            "keygen_time": keygen_time,

            "encryption_time": encryption_time,

            "total_time": total_time,

            "feature_vectors": len(dataset),

            "padded_length": padded_length,

            "chunks_per_vector": padded_length // 256,

            "genuine_pairs": len(genuine_pairs),

            "genuine_eval_time": genuine_eval_time,

            "genuine_decrypt_time": genuine_decrypt_time,

            "genuine_total_time": genuine_total_time,

            "imposter_pairs": len(imposter_pairs),

            "imposter_eval_time": imposter_eval_time,

            "imposter_decrypt_time": imposter_decrypt_time,

            "imposter_total_time": imposter_total_time,

            "total_pairs": total_pairs,

            "total_eval_time": total_eval_time,

            "total_decrypt_time": total_decrypt_time,

            "total_evaluation_time": total_evaluation_time

    }

    # 10. Print statistics

    print_statistics(statistics)

    # 11. Save complete experiment

    output_file = dataset_path / "face_ahe_far_frr.json"

    save_experiment(
        output_file,
        genuine_results,
        imposter_results,
        statistics,
        biometric_metrics
    )


    

# ============================================================
# 14. EXECUTION
# ============================================================

if __name__ == "__main__":

    main()