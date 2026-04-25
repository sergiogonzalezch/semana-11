# setup_data.py
import os
import shutil
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
import chromadb


DOCUMENTS = {
    "menu_cafe_aurora.txt": """Café Aurora es una cafetería artesanal fundada en 2018 en la Ciudad de México.
Nuestro menú combina recetas tradicionales mexicanas con técnicas modernas de preparación.

Bebidas calientes:
- Café de olla Aurora: $55 MXN — café de grano tostado con piloncillo, canela y anís estrella
- Latte de mazapán: $72 MXN — espresso doble con leche vaporizada y mazapán artesanal
- Chocolate oaxaqueño: $65 MXN — chocolate de mesa con agua o leche, batido con molinillo
- Matcha ceremonial: $78 MXN — matcha grado ceremonial de Uji, Japón

Bebidas frías:
- Cold brew 12 horas: $60 MXN — extracción en frío durante 12 horas, servido con hielo
- Horchata con espresso: $68 MXN — horchata casera de arroz con un shot de espresso
- Limonada de albahaca: $50 MXN — limón, albahaca fresca, miel de agave

Todos los precios incluyen IVA. Descuento del 10% para empleados.
Horario de cocina: 7:00 AM a 8:00 PM. Bebidas hasta las 9:00 PM.""",

    "historia_cafe_aurora.txt": """Café Aurora fue fundado por los hermanos Mariana y Rodrigo Espinoza en septiembre de 2018.
La primera sucursal abrió en la colonia Roma Norte de la Ciudad de México.

El nombre "Aurora" viene de su abuela Aurora Mendoza, quien les enseñó a preparar
café de olla en su cocina de Oaxaca cuando eran niños.

Sucursales actuales:
- Roma Norte (original): Calle Orizaba 87, abierta desde septiembre 2018
- Coyoacán: Av. Francisco Sosa 215, abierta desde marzo 2020
- Condesa: Calle Tamaulipas 43, abierta desde noviembre 2022

Misión: Ofrecer café de especialidad mexicano en un ambiente cálido y accesible,
apoyando directamente a productores de Oaxaca, Chiapas y Veracruz.

Reconocimientos:
- "Mejor cafetería nueva" por Revista Chilango (2019)
- Certificación de comercio justo con cooperativa cafetalera de Pluma Hidalgo, Oaxaca
- Finalistas en el Campeonato Nacional de Baristas 2023 (Rodrigo Espinoza)

Café Aurora tuesta su propio café en un tostador Probat de 5 kg ubicado en la sucursal
de Roma Norte. El proceso de tueste se realiza cada martes y jueves.""",

    "politicas_empleados.txt": """Políticas internas de Café Aurora — Actualizado enero 2026.

Horarios de trabajo:
- Turno matutino: 6:30 AM a 2:30 PM
- Turno vespertino: 2:00 PM a 10:00 PM
- Los turnos tienen 30 minutos de traslape para el traspaso de caja y pendientes

Vacaciones:
- Primer año: 12 días de vacaciones
- Segundo año en adelante: 14 días de vacaciones
- Las vacaciones deben solicitarse con mínimo 15 días de anticipación
- No se permiten vacaciones en la última semana de diciembre (temporada alta)

Código de vestimenta:
- Mandil oficial de Café Aurora (proporcionado por la empresa)
- Calzado cerrado antiderrapante obligatorio
- Cabello recogido al preparar alimentos
- Se permite un máximo de 2 accesorios visibles por persona

Beneficios:
- Una bebida gratis por turno trabajado
- 30% de descuento en alimentos durante turno
- Capacitación barista certificada después de 3 meses""",

    "proceso_pedidos.txt": """Proceso de pedidos y servicio a domicilio de Café Aurora.

Pedidos en sucursal:
1. El cliente ordena en la barra o por la app "Aurora App"
2. El barista confirma el pedido y cobra
3. Tiempo de preparación estimado: 5-8 minutos para bebidas, 15-20 para alimentos
4. Se llama al cliente por nombre cuando el pedido está listo

Servicio a domicilio:
- Disponible de 8:00 AM a 7:00 PM
- Radio de entrega: 5 km desde cada sucursal
- Costo de envío: $25 MXN (gratis en pedidos mayores a $200 MXN)
- Plataformas: Aurora App, Uber Eats, Rappi
- Tiempo estimado de entrega: 25-40 minutos

Pedidos para eventos (catering):
- Mínimo 48 horas de anticipación
- Pedido mínimo: 20 bebidas o $1,500 MXN
- Incluye vasos biodegradables y servicio de barista en sitio
- Contacto: eventos@cafeaurora.mx o teléfono 55-1234-5678
- Descuento del 15% para pedidos recurrentes (empresas)

Métodos de pago: efectivo, tarjeta, transferencia SPEI, CoDi.
No se aceptan cheques. Facturación disponible con RFC.""",

    "promociones_cafe_aurora.txt": """Promociones especiales de Cafe Aurora - Marzo 2026.

Lunes de cortado: 20% de descuento en cortado doble todo el dia.
Martes de reposteria: compra un cafe y lleva una galleta artesanal gratis.
Miercoles de matcha: matcha latte a precio especial de $65 MXN (precio regular $78).
Jueves de cold brew: cold brew 12 horas por $50 MXN (precio regular $60).
Viernes social: 2x1 en cualquier bebida caliente despues de las 5 PM.

Valido en todas las sucursales: Roma Norte, Coyoacan y Condesa.
No acumulable con descuento de empleados.
Vigencia: 1 al 31 de marzo de 2026.""",
}

CHROMA_PATH = "./chroma_db_advanced"
COLLECTION_NAME = "cafe_aurora_v2"


def main():
    os.makedirs("docs", exist_ok=True)
    for filename, content in DOCUMENTS.items():
        with open(f"docs/{filename}", "w", encoding="utf-8") as f:
            f.write(content)
    print(f"📄 {len(DOCUMENTS)} documentos creados en docs/")

    documents = []
    for filename in sorted(os.listdir("docs")):
        if filename.endswith(".txt"):
            loader = TextLoader(f"docs/{filename}", encoding="utf-8")
            documents.extend(loader.load())

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(documents)
    print(f"✂️  {len(chunks)} chunks creados")

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    if os.path.exists(CHROMA_PATH):
        shutil.rmtree(CHROMA_PATH)

    chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        client=chroma_client,
        collection_name=COLLECTION_NAME
    )
    print(f"✅ Vectorstore creado: {CHROMA_PATH} ({len(chunks)} chunks)")


if __name__ == "__main__":
    main()