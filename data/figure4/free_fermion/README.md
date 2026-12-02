# Figure 4(a,b): free-fermion cooling

L=40, open boundaries, initial Neel state and a vacuum bath reset at every channel. The system Hamiltonian is `sum_i (X_i X_{i+1}+Y_i Y_{i+1})` in the system-only spin representation. The interleaved system/bath representation includes the Jordan–Wigner Z on the intervening bath; replacing it by ordinary XX+YY on supersites would be a different model. The bath couples to the local system Majorana `c_i+c_i†`.

All four cases use the sharp-cutoff filter parameters `(a,b,delta_a,delta_b)=(5,0.25,1,0.125)`, alpha=1, t_max=2 and tau=0.05. There are ten forward/backward pairs. The system step is an ordered-bond Strang palindrome, surrounded by half local system/bath steps. The backward channel uses literal adjoints in reverse order.

LPDO cases use (D,K)=(50,2)/(100,2), exact signed bath tracing, two local disentangler sweeps for initialization and two sequential coupled-polar periods. The maximum is 200 cycles, with relative plateau 1e-6 over five cycles. The density-MPO cases use chi=50/100 and direct evolution of the vectorized density operator. Their positivity is not guaranteed by truncation.

`fermionic_filter_eq3.json` contains energy, system Renyi-2 entropy in bits, ZZ correlations and Gaussian reference endpoints. The plot selects initial and backward-channel points. The included Gaussian solver uses identical Trotter steps and includes anomalous correlations. Its continuous-time control is not plotted. `reference/parameters.json` documents the reference model.

Example: `python reproduce.py run --case free_fermion_D50_K2 --device cuda:0 --output outputs/free_D50`.
