/* One 50 Hz step for independent native MuJoCo worlds with the same 500 Hz PD loop.
   The Python wrapper owns the models, data, and contiguous double buffers.
   Solver warm starts are disabled in the StrideCheck body. No external forces here. */
#include <mujoco/mujoco.h>
#include <stdint.h>
#include <math.h>
#include <string.h>

int sc_step(int n, int threads, const uintptr_t *models, const uintptr_t *workers,
            const double *constants, const double *x, const double *u,
            const double *params, double *out) {
    const double *rest = constants, *kp=rest+17, *kd=kp+17, *limits=kd+17;
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (int i=0;i<n;i++) {
        const double *p=params+i*3;
        const mjModel *m=(const mjModel*)models[(int)p[0]];
        mjData *d=(mjData*)workers[i];
        memcpy(d->qpos,x+i*47,24*sizeof(double));
        memcpy(d->qvel,x+i*47+24,23*sizeof(double));
        double effort=0;
        for (int j=0;j<10;j++) {
            double sum=0;
            for(int k=0;k<17;k++) {
                double tau=kp[k]*p[1]*(rest[k]+0.38*u[i*17+k]-d->qpos[k+7])-kd[k]*p[2]*d->qvel[k+6];
                double v=tau/limits[k];
                d->ctrl[k]=v>1 ? 1 : (v< -1 ? -1 : v);
                sum+=d->ctrl[k]*d->ctrl[k];
            }
            effort+=sum/170.;
            mj_step(m,d);
        }
        mj_fwdPosition(m,d);
        double *z=out+59*i;
        memcpy(z,d->qpos,24*sizeof(double));
        memcpy(z+24,d->qvel,23*sizeof(double));
        memcpy(z+47,d->site_xpos,3*sizeof(double));
        memcpy(z+50,d->xpos+27,3*sizeof(double));
        memcpy(z+53,d->xpos+36,3*sizeof(double));
        z[56]=z[57]=0;
        for(int k=0;k<d->ncon;k++) {
            const mjContact *c=d->contact+k;
            if(c->efc_address<0 || (c->geom[0]!=0 && c->geom[1]!=0)) continue;
            int b=m->geom_bodyid[c->geom[0]+c->geom[1]];
            if (b==9 || b==12) z[56+(b==12)]=1;
        }
        z[58]=effort;
    }
    return 0;
}
