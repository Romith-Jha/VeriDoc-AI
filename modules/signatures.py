
import os
import base64

from cryptography.hazmat.primitives.asymmetric import rsa, padding
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.exceptions import InvalidSignature


# Key storage configuration
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

KEY_DIR = os.path.join(BASE_DIR, "keys")

PRIVATE_KEY_PATH = os.path.join(KEY_DIR, "private_key.pem")
PUBLIC_KEY_PATH = os.path.join(KEY_DIR, "public_key.pem")


# Generate RSA key pair
def generate_keys():

    os.makedirs(KEY_DIR, exist_ok=True)

    private_key = rsa.generate_private_key(
        public_exponent=65537,
        key_size=2048
    )

    public_key = private_key.public_key()

    # Save private key
    with open(PRIVATE_KEY_PATH, "wb") as file:
        file.write(
            private_key.private_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PrivateFormat.PKCS8,
                encryption_algorithm=serialization.NoEncryption()
            )
        )

    # Save public key
    with open(PUBLIC_KEY_PATH, "wb") as file:
        file.write(
            public_key.public_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PublicFormat.SubjectPublicKeyInfo
            )
        )


# Load private key
def load_private_key():

    with open(PRIVATE_KEY_PATH, "rb") as file:
        return serialization.load_pem_private_key(
            file.read(),
            password=None
        )


# Load public key
def load_public_key():

    with open(PUBLIC_KEY_PATH, "rb") as file:
        return serialization.load_pem_public_key(file.read())


# Sign verification data
def sign_data(data):

    private_key = load_private_key()

    signature = private_key.sign(
        data,
        padding.PSS(
            mgf=padding.MGF1(hashes.SHA256()),
            salt_length=padding.PSS.MAX_LENGTH
        ),
        hashes.SHA256()
    )

    return base64.b64encode(signature).decode("utf-8")


# Verify digital signature
def verify_signature(data, signature):

    public_key = load_public_key()

    try:
        signature_bytes = base64.b64decode(
            signature,
            validate=True
        )

        public_key.verify(
            signature_bytes,
            data,
            padding.PSS(
                mgf=padding.MGF1(hashes.SHA256()),
                salt_length=padding.PSS.MAX_LENGTH
            ),
            hashes.SHA256()
        )

        return True

    except (InvalidSignature, ValueError):
        return False
