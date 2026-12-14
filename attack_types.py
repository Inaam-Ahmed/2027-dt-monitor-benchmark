"""Attack primitive types for the 50 HAI 21.03 test events, in time order (test1..test5),
transcribed from the HAI technical details document (HAI 21.03 attack table).
SP = set-point, CO = controller output, PV = process-variable manipulation."""
EVENTS=[
 # test1: A101-A105
 'SP','SP','CO','CO','SP',
 # test2: A201-A220
 'SP','SP+PV','CO','SP+PV','SP','CO+PV','SP','SP+PV','SP','CO+PV',
 'SP','SP+PV','CO+PV','CO','CO+PV','CO','SP','CO','CO','CO',
 # test3: A301-A308
 'CO+SP','SP+PV+SP','CO+CO','SP+SP','CO+SP','SP+SP','CO+SP','CO+PV+SP',
 # test4: A401-A405
 'CO+SP+PV','SP+PV+CO','SP+PV+CO','CO+PV+CO+PV','SP+CO',
 # test5: A501-A512
 'CO+SP','CO+PV+CO','SP+PV+CO','CO+CO','SP+SP','CO+PV+CO','SP+SP','CO+CO','SP+CO','SP+CO+PV','SP+CO','SP+CO+PV',
]
assert len(EVENTS)==50
def category(t):
    s=set(t.split('+'))
    if 'PV' in s: return 'PV'
    if s=={'SP'}: return 'SP'
    if s=={'CO'}: return 'CO'
    return 'SP+CO'
CAT=[category(t) for t in EVENTS]
