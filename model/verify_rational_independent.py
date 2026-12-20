"""Polynomial arithmetic for the Galerkin stability calculation."""
from fractions import Fraction as F
import sympy as sp

ZERO=(0,0,0,0)


def add(*polys):
    result={}
    for poly in polys:
        for power,value in poly.items():
            result[power]=result.get(power,F(0))+value
    return {p:c for p,c in result.items() if c}


def scale(poly,value):
    return {p:c*value for p,c in poly.items() if c*value}


def multiply(a,b):
    result={}
    for pa,ca in a.items():
        for pb,cb in b.items():
            p=tuple(x+y for x,y in zip(pa,pb))
            result[p]=result.get(p,F(0))+ca*cb
    return {p:c for p,c in result.items() if c}


def differentiate(poly,axis):
    result={}
    for p,c in poly.items():
        if p[axis]:
            q=list(p);q[axis]-=1;result[tuple(q)]=c*p[axis]
    return result


def matrix_polynomial(matrix,basis):
    result={}
    for i,p in enumerate(basis):
        for j,q in enumerate(basis):
            k=tuple(a+b for a,b in zip(p,q))
            result[k]=result.get(k,F(0))+matrix[i][j]
    return {p:c for p,c in result.items() if c}


def physical_polynomial(terms,scales):
    result={}
    for p,c in terms:
        value=F(c)
        for s,power in zip(scales,p):value*=s**power
        result[p]=result.get(p,F(0))+value
    return result


def field(controller,scales):
    u=physical_polynomial(zip(map(tuple,controller['powers']),controller['coeff']),scales)
    first=[((1,0,0,0),'.0471'),((0,1,0,0),'.9431'),((0,1,1,0),'.0292'),
           ((1,0,1,0),'-.0226'),((0,0,1,1),'.0358'),((0,0,0,1),'-.7416')]
    second=[((1,0,0,0),'-.9431'),((1,0,1,0),'-.0292'),((0,1,0,0),'.0471'),
            ((0,1,1,0),'-.0226'),((0,0,1,1),'.206'),((0,0,0,1),'-.5245')]
    third=[((2,0,0,0),'.0226'),((1,0,0,1),'-.0358'),((0,2,0,0),'.0226'),
           ((0,1,0,1),'-.206'),((0,0,1,0),'-.0602'),((0,0,0,1),'-.0164'),((0,0,0,2),'.011')]
    raw=[add(physical_polynomial(first,scales),scale(u,F('.0558'))),
         add(physical_polynomial(second,scales),scale(u,F('-.0182'))),
         physical_polynomial(third,scales),u]
    return [scale(poly,1/scales[i]) for i,poly in enumerate(raw)]


def sylvester(matrix):
    symmetric=all(matrix[i][j]==matrix[j][i] for i in range(len(matrix)) for j in range(len(matrix)))
    if not symmetric:return {'positive_definite':False,'symmetric':False}
    M=sp.Matrix([[sp.Rational(x.numerator,x.denominator) for x in row] for row in matrix])
    determinants=[M[:i,:i].det(method='domain-ge') for i in range(1,M.rows+1)]
    return {'symmetric':True,'positive_definite':all(d>0 for d in determinants),
            'leading_principal_determinants':[str(d) for d in determinants]}


