#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Every device command a driver offers must resolve to a function.

Creates a device with every device extension the ICD advertises (and every
instance extension) and asks vkGetDeviceProcAddr for each command that vk.xml
says the device's core version or an enabled extension provides, honoring
<require depends=...>. A NULL answer is a hole in the dispatch table: an
application that calls it jumps to address 0. Talks to the ICD directly, not
through a loader. Not caught: a non-NULL forwarder (vk_common) whose target
is missing. Exit 0: none missing, 1: some missing, 77: no device.

usage: check-device-entrypoints.py <vk.xml> <libvulkan_icd.so>
"""
import ctypes as C
import re
import sys
import xml.etree.ElementTree as ET

xml_path, icd_path = sys.argv[1], sys.argv[2]

# ---- vk.xml: which commands each version / extension provides -------------
root = ET.parse(xml_path).getroot()

def for_vulkan(el):
    api = el.get('api') or el.get('supported')
    return api is None or 'vulkan' in api.split(',')

# command name -> name of the command it aliases (or itself)
target = {}
first_param = {}
for cmd in root.find('commands'):
    if not for_vulkan(cmd):
        continue
    if cmd.get('alias'):
        target[cmd.get('name')] = cmd.get('alias')
        continue
    name = cmd.find('proto/name').text
    target[name] = name
    params = cmd.findall('param')
    first_param[name] = params[0].find('type').text if params else None

def is_device_command(name):
    while target[name] != name:
        name = target[name]
    return first_param[name] in ('VkDevice', 'VkCommandBuffer', 'VkQueue')

# (provider, depends expression or None, command)
provides = []
for feat in root.findall('feature'):
    if for_vulkan(feat):
        for req in feat.findall('require'):
            if for_vulkan(req):
                provides += [(feat.get('name'), req.get('depends'), c.get('name'))
                             for c in req.findall('command')]
for ext in root.find('extensions'):
    if for_vulkan(ext):
        for req in ext.findall('require'):
            if for_vulkan(req):
                provides += [(ext.get('name'), req.get('depends'), c.get('name'))
                             for c in req.findall('command')]

def holds(expr, have):
    # vk.xml dependency syntax: ',' is or, '+' is and, parentheses group.
    py = re.sub(r'[A-Za-z0-9_:]+', lambda m: str(m.group(0) in have), expr)
    return eval(py.replace(',', ' or ').replace('+', ' and '))

# ---- the ICD ---------------------------------------------------------------
icd = C.CDLL(icd_path)
icd.vk_icdGetInstanceProcAddr.restype = C.c_void_p
icd.vk_icdGetInstanceProcAddr.argtypes = [C.c_void_p, C.c_char_p]
if hasattr(icd, 'vk_icdNegotiateLoaderICDInterfaceVersion'):
    icd.vk_icdNegotiateLoaderICDInterfaceVersion(C.byref(C.c_uint32(7)))

def gipa(instance, name, restype, *argtypes):
    addr = icd.vk_icdGetInstanceProcAddr(instance, name.encode())
    assert addr, name
    return C.CFUNCTYPE(restype, *argtypes)(addr)

class ExtensionProperties(C.Structure):
    _fields_ = [('extensionName', C.c_char * 256), ('specVersion', C.c_uint32)]

class ApplicationInfo(C.Structure):
    _fields_ = [('sType', C.c_int), ('pNext', C.c_void_p),
                ('pApplicationName', C.c_char_p), ('applicationVersion', C.c_uint32),
                ('pEngineName', C.c_char_p), ('engineVersion', C.c_uint32),
                ('apiVersion', C.c_uint32)]

class InstanceCreateInfo(C.Structure):
    _fields_ = [('sType', C.c_int), ('pNext', C.c_void_p), ('flags', C.c_uint32),
                ('pApplicationInfo', C.POINTER(ApplicationInfo)),
                ('enabledLayerCount', C.c_uint32), ('ppEnabledLayerNames', C.c_void_p),
                ('enabledExtensionCount', C.c_uint32),
                ('ppEnabledExtensionNames', C.POINTER(C.c_char_p))]

class DeviceQueueCreateInfo(C.Structure):
    _fields_ = [('sType', C.c_int), ('pNext', C.c_void_p), ('flags', C.c_uint32),
                ('queueFamilyIndex', C.c_uint32), ('queueCount', C.c_uint32),
                ('pQueuePriorities', C.POINTER(C.c_float))]

class DeviceCreateInfo(C.Structure):
    _fields_ = [('sType', C.c_int), ('pNext', C.c_void_p), ('flags', C.c_uint32),
                ('queueCreateInfoCount', C.c_uint32),
                ('pQueueCreateInfos', C.POINTER(DeviceQueueCreateInfo)),
                ('enabledLayerCount', C.c_uint32), ('ppEnabledLayerNames', C.c_void_p),
                ('enabledExtensionCount', C.c_uint32),
                ('ppEnabledExtensionNames', C.POINTER(C.c_char_p)),
                ('pEnabledFeatures', C.c_void_p)]

def extension_names(enumerate_fn, *handle):
    count = C.c_uint32()
    assert enumerate_fn(*handle, None, C.byref(count), None) == 0
    props = (ExtensionProperties * count.value)()
    assert enumerate_fn(*handle, None, C.byref(count), props) == 0
    return [p.extensionName for p in props[:count.value]]

def c_strings(names):
    return (C.c_char_p * len(names))(*names), len(names)

def VK_API_VERSION(major, minor):
    return (major << 22) | (minor << 12)

enum_inst_ext = gipa(None, 'vkEnumerateInstanceExtensionProperties', C.c_int,
                     C.c_char_p, C.POINTER(C.c_uint32), C.c_void_p)
inst_exts = extension_names(enum_inst_ext)
app = ApplicationInfo(0, None, b'check-device-entrypoints', 0, None, 0,
                      VK_API_VERSION(1, 4))
names, n = c_strings(inst_exts)
create_instance = gipa(None, 'vkCreateInstance', C.c_int,
                       C.POINTER(InstanceCreateInfo), C.c_void_p, C.POINTER(C.c_void_p))
instance = C.c_void_p()
assert create_instance(InstanceCreateInfo(1, None, 0, C.pointer(app), 0, None, n, names),
                       None, C.byref(instance)) == 0

enum_pdev = gipa(instance, 'vkEnumeratePhysicalDevices', C.c_int,
                 C.c_void_p, C.POINTER(C.c_uint32), C.POINTER(C.c_void_p))
count = C.c_uint32()
enum_pdev(instance, C.byref(count), None)
if not count.value:
    print('no physical device')
    sys.exit(77)
pdevs = (C.c_void_p * count.value)()
enum_pdev(instance, C.byref(count), pdevs)

get_props = gipa(instance, 'vkGetPhysicalDeviceProperties', None, C.c_void_p, C.c_void_p)
enum_dev_ext = gipa(instance, 'vkEnumerateDeviceExtensionProperties', C.c_int,
                    C.c_void_p, C.c_char_p, C.POINTER(C.c_uint32), C.c_void_p)
create_device = gipa(instance, 'vkCreateDevice', C.c_int, C.c_void_p,
                     C.POINTER(DeviceCreateInfo), C.c_void_p, C.POINTER(C.c_void_p))
gdpa = gipa(instance, 'vkGetDeviceProcAddr', C.c_void_p, C.c_void_p, C.c_char_p)
destroy_device = gipa(instance, 'vkDestroyDevice', None, C.c_void_p, C.c_void_p)

missing_any = False
for pdev in pdevs:
    props = C.create_string_buffer(4096)  # VkPhysicalDeviceProperties: apiVersion first
    get_props(pdev, props)
    api = C.c_uint32.from_buffer(props).value
    dev_name = props.raw[20:276].split(b'\0')[0].decode()
    dev_exts = extension_names(enum_dev_ext, pdev)

    have = {e.decode() for e in inst_exts + dev_exts}
    have |= {f'VK_VERSION_1_{m}' for m in range(16)
             if VK_API_VERSION(1, m) <= min(api, VK_API_VERSION(1, 4))}

    prio = C.c_float(1.0)
    queue = DeviceQueueCreateInfo(2, None, 0, 0, 1, C.pointer(prio))
    names, n = c_strings(dev_exts)
    device = C.c_void_p()
    res = create_device(pdev, DeviceCreateInfo(3, None, 0, 1, C.pointer(queue), 0, None,
                                               n, names, None),
                        None, C.byref(device))
    assert res == 0, f'vkCreateDevice with every advertised extension: {res}'

    missing = sorted({cmd for provider, depends, cmd in provides
                      if provider in have and (not depends or holds(depends, have))
                      and is_device_command(cmd)
                      and not gdpa(device, cmd.encode())})
    print(f'{dev_name}: {len(dev_exts)} device extensions, {len(missing)} missing commands')
    for cmd in missing:
        print(f'  NULL: {cmd} ({", ".join(sorted({p for p, d, c in provides if c == cmd and p in have}))})')
    missing_any |= bool(missing)
    destroy_device(device, None)

gipa(instance, 'vkDestroyInstance', None, C.c_void_p, C.c_void_p)(instance, None)
sys.exit(1 if missing_any else 0)
