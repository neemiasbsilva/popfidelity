void R_init_popfidelity_extendr(void *dll);
void register_extendr_panic_hook(void);

void R_init_popfidelity(void *dll) {
    register_extendr_panic_hook();
    R_init_popfidelity_extendr(dll);
}
