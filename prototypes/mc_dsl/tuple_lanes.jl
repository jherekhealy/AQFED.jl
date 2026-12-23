# Lanes as a plain tuple of W numbers. The same role as Vec{W,T} of SIMD.jl, but an ordinary Julia aggregate: LLVM
# vectorizes the elementwise loops itself (SLP), and Enzyme differentiates it like any tuple (it fails on structs
# holding LLVM vector types).
struct TL{W,T}
    v::NTuple{W,T}
end
@inline TL{W,T}(x::Number) where {W,T} = TL{W,T}(ntuple(_ -> T(x), Val(W)))
Base.length(::Type{<:TL{W}}) where {W} = W
@inline Base.getindex(a::TL, j::Int) = a.v[j]
@inline Base.zero(::Type{TL{W,T}}) where {W,T} = TL{W,T}(zero(T))
@inline Base.one(::Type{TL{W,T}}) where {W,T} = TL{W,T}(one(T))
@inline Base.zero(a::TL) = zero(typeof(a))
@inline Base.one(a::TL) = one(typeof(a))
Base.convert(::Type{TL{W,T}}, a::TL{W,T}) where {W,T} = a
Base.convert(::Type{TL{W,T}}, x::Real) where {W,T} = TL{W,T}(x)

for op in (:+, :-, :*, :/, :max, :min)
    @eval begin
        @inline Base.$op(a::TL{W,T}, b::TL{W,T}) where {W,T} = TL{W,T}(map($op, a.v, b.v))
        @inline Base.$op(a::TL{W,T}, b::Real) where {W,T} = (c = T(b); TL{W,T}(map(x -> $op(x, c), a.v)))
        @inline Base.$op(a::Real, b::TL{W,T}) where {W,T} = (c = T(a); TL{W,T}(map(x -> $op(c, x), b.v)))
    end
end
@inline Base.:^(a::TL{W,T}, n::Integer) where {W,T} = TL{W,T}(map(x -> x^n, a.v))
@inline Base.:^(a::TL{W,T}, b::Real) where {W,T} = (c = T(b); TL{W,T}(map(x -> x^c, a.v)))
for op in (:-, :exp, :log, :sqrt, :abs, :inv)
    @eval @inline Base.$op(a::TL{W,T}) where {W,T} = TL{W,T}(map($op, a.v))
end
for op in (:>=, :>, :<=, :<, :(==), :!=)
    @eval begin
        @inline Base.$op(a::TL{W}, b::TL{W}) where {W} = TL{W,Bool}(map($op, a.v, b.v))
        @inline Base.$op(a::TL{W,T}, b::Real) where {W,T} = (c = T(b); TL{W,Bool}(map(x -> $op(x, c), a.v)))
        @inline Base.$op(a::Real, b::TL{W,T}) where {W,T} = (c = T(a); TL{W,Bool}(map(x -> $op(c, x), b.v)))
    end
end
@inline Base.:&(a::TL{W,Bool}, b::TL{W,Bool}) where {W} = TL{W,Bool}(map(&, a.v, b.v))
@inline Base.:|(a::TL{W,Bool}, b::TL{W,Bool}) where {W} = TL{W,Bool}(map(|, a.v, b.v))
@inline Base.:!(a::TL{W,Bool}) where {W} = TL{W,Bool}(map(!, a.v))
@inline Base.all(a::TL{W,Bool}) where {W} = all(a.v)
@inline Base.any(a::TL{W,Bool}) where {W} = any(a.v)
@inline Base.sum(a::TL) = sum(a.v)
@inline Base.ifelse(c::TL{W,Bool}, a::TL{W,T}, b::TL{W,T}) where {W,T} = TL{W,T}(map(ifelse, c.v, a.v, b.v))
@inline Base.ifelse(c::TL{W,Bool}, a::Real, b::TL{W,T}) where {W,T} = ifelse(c, TL{W,T}(a), b)
@inline Base.ifelse(c::TL{W,Bool}, a::TL{W,T}, b::Real) where {W,T} = ifelse(c, a, TL{W,T}(b))
@inline Base.ifelse(c::TL{W,Bool}, a::Real, b::Real) where {W} = ifelse(c, TL{W,Float64}(a), TL{W,Float64}(b))
