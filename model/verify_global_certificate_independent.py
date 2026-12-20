"""Verify the quartic Lyapunov identities for the 12-term Galerkin system."""
from fractions import Fraction as F
from pathlib import Path
import copy
import json
import verify_rational_independent as algebra

HERE = Path(__file__).resolve().parent
SOURCE = HERE/'reduced_face_exact.json'
raw = SOURCE.read_bytes()
r = json.loads(raw, parse_float=F)
scales = [F(v) for v in r['scale']]
delta = F(r['delta'])
V = {tuple(p): F(c) for p,c in zip(r['V_powers'],r['V_coefficients_exact']) if F(c)}
P = [[F(v) for v in row] for row in r['V_Gram_exact']]
Q = [[F(v) for v in row] for row in r['derivative_Gram_exact']]
basisP = list(map(tuple,r['V_basis']))
basisQ = list(map(tuple,r['derivative_basis']))
unit = [tuple(int(i==j) for i in range(4)) for j in range(4)]
norm2 = {tuple(2*v for v in p):F(1) for p in unit}


def derivative_identity(controller):
    field = algebra.field(controller, scales)
    dV = algebra.add(*(algebra.multiply(algebra.differentiate(V,j),field[j]) for j in range(4)))
    return algebra.add(algebra.scale(dV,-1),algebra.scale(norm2,-delta),
                       algebra.scale(algebra.matrix_polynomial(Q,basisQ),-1))


positive_identity = algebra.add(V,algebra.scale(norm2,-delta),
                               algebra.scale(algebra.matrix_polynomial(P,basisP),-1))
negative_identity = derivative_identity(r['controller'])
Pcheck = algebra.sylvester(P)
Qcheck = algebra.sylvester(Q)
frozen_path = HERE/'frozen_sparse.json'
frozen = json.loads(frozen_path.read_text(),parse_float=F)
same_controller = r['controller']['coeff'] == frozen['coeff'] and r['controller']['powers'] == frozen['powers']
proper = not positive_identity and delta>0 and Pcheck['positive_definite']
strict_derivative = not negative_identity and delta>0 and Qcheck['positive_definite']
changed = copy.deepcopy(r['controller'])
changed['coeff'][1] += F(1,1000)
reject_changed_controller = bool(derivative_identity(changed))
badP = copy.deepcopy(P)
badP[0][0] = -abs(badP[0][0])-1
reject_indefinite_Gram = not algebra.sylvester(badP)['positive_definite']
result = {'scope':'Global asymptotic stability and forward completeness for the continuous 12-term Galerkin model at the stated coefficients.',
          'exclusions':['global exponential claim','sampled/delayed/noisy implementation','uncertainty in model coefficients','DNS/physical validity at arbitrary amplitude'],
          'source':SOURCE.name,
          'frozen_controller_matches_exactly':same_controller,
          'all_scale_entries_positive':all(v>0 for v in scales),'delta_exact':str(delta),
          'V_has_no_constant_or_linear_terms':all(sum(p)>=2 for p in V),
          'V_degree':max(map(sum,V)),'V_Gram_dimension':len(P),'derivative_Gram_dimension':len(Q),
          'V_lower_bound_identity_exact':not positive_identity,'V_residual_terms':len(positive_identity),
          'derivative_identity_exact':not negative_identity,'derivative_residual_terms':len(negative_identity),
          'V_Gram_sylvester':Pcheck,'derivative_Gram_sylvester':Qcheck,
          'negative_controls':{'changed_controller_rejected':reject_changed_controller,
                               'indefinite_Gram_rejected':reject_indefinite_Gram},
          'V_proper_positive_definite':proper,'derivative_strictly_negative_off_origin':strict_derivative}
result['all_passed'] = bool(same_controller and all(v>0 for v in scales) and proper and strict_derivative
                            and all(sum(p)>=2 for p in V) and reject_changed_controller and reject_indefinite_Gram)
(HERE/'global_certificate_independent_verification.json').write_text(json.dumps(result,indent=2)+'\n')
assert result['all_passed']
print(json.dumps({k:result[k] for k in ['V_degree','V_Gram_dimension','derivative_Gram_dimension','V_proper_positive_definite','derivative_strictly_negative_off_origin','negative_controls','all_passed']},indent=2))
