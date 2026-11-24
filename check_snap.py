with open('dialogue_mind.bin', 'rb') as f:
    data = f.read()

import struct
print('File size:', len(data))
