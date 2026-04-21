import subprocess
import sys
import os

def get_basicsr_location():
    result = subprocess.run([sys.executable, '-m', 'pip', 'show', 'basicsr'], capture_output=True, text=True)
    for line in result.stdout.split('\n'):
        if line.startswith('Location:'):
            return line.split('Location:')[1].strip()
    return None

def patch_diffjpeg(basicsr_path):
    path = os.path.join(basicsr_path, 'basicsr', 'utils', 'diffjpeg.py')
    if not os.path.exists(path):
        print(f"No encontrado: {path}")
        return False
    with open(path, 'r') as f:
        content = f.read()
    if 'torch.tensor(y_table.astype(float)' in content:
        print("diffjpeg.py ya está parcheado, omitiendo.")
        return True
    content = content.replace(
        'torch.from_numpy(y_table)',
        'torch.tensor(y_table.astype(float), dtype=torch.float32)'
    )
    content = content.replace(
        'torch.from_numpy(c_table)',
        'torch.tensor(c_table.astype(float), dtype=torch.float32)'
    )
    with open(path, 'w') as f:
        f.write(content)
    print(f"diffjpeg.py parcheado correctamente.")
    return True

def patch_degradations(basicsr_path):
    path = os.path.join(basicsr_path, 'basicsr', 'data', 'degradations.py')
    if not os.path.exists(path):
        print(f"No encontrado: {path}")
        return False
    with open(path, 'r') as f:
        content = f.read()
    if 'from torchvision.transforms.functional import rgb_to_grayscale' in content:
        print("degradations.py ya está parcheado, omitiendo.")
        return True
    content = content.replace(
        'from torchvision.transforms.functional_tensor import rgb_to_grayscale',
        'from torchvision.transforms.functional import rgb_to_grayscale'
    )
    with open(path, 'w') as f:
        f.write(content)
    print(f"degradations.py parcheado correctamente.")
    return True

if __name__ == '__main__':
    basicsr_path = get_basicsr_location()
    if not basicsr_path:
        print("ERROR: No se encontró basicsr. Asegúrate de haberlo instalado primero.")
        sys.exit(1)

    print(f"basicsr encontrado en: {basicsr_path}")
    ok1 = patch_diffjpeg(basicsr_path)
    ok2 = patch_degradations(basicsr_path)

    if ok1 and ok2:
        print("\nTodos los parches aplicados correctamente.")
    else:
        print("\nAlgunos parches fallaron. Revisa los mensajes anteriores.")
        sys.exit(1)
