// SPDX-License-Identifier: Apache-2.0
#include <BasicX/SPXTensorReaderCABI.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "Usage: reader MODEL.spx TENSOR_INDEX\n");
        return 2;
    }
    char *end;
    uint64_t index = strtoull(argv[2], &end, 10);
    if (!*argv[2] || *end || argv[2][0] == '-') return 2;
    void *file = basicx_spx_container_open_v1(argv[1]);
    if (!file) {
        fprintf(stderr, "%s\n", basicx_spx_container_error_v1());
        return 1;
    }
    int status = 1;
    void *reader = basicx_spx_reader_create_v1(file);
    if (reader) {
        const BasicXSPXTensorV1 *t = basicx_spx_reader_tensor_v1(reader, index);
        if (!t) goto done;
        printf("%s %s %s padding=%u\n", t->name, t->codec, t->layout, t->paddingColumns);
        for (uint32_t i = 0; i < t->fieldCount; ++i) {
            const BasicXSPXFieldV1 *f = t->fields + i;
            const void *view = basicx_spx_reader_field_v1(reader, index, i);
            if (!view) goto done;
            printf("%s %s bytes=%" PRIu64 " alignment=%" PRIu64 "\n", f->name, f->dtype, f->bytes, f->alignment);
        }
        float value;
        if (!basicx_spx_reader_decode_v1(reader,index,0,1,&value)) goto done;
        printf("reference[0]=%.9g\n", value);
        status = 0;
    }
done:
    if (status) fprintf(stderr, "%s\n", basicx_spx_reader_error_v1());
    if (reader) basicx_spx_reader_close_v1(reader);
    basicx_spx_container_close_v1(file);
    return status;
}
