import type {MacroDomain} from '../types/dataset';
const label=(id:string,vi:string,en:string,color:string)=>({id,vi,en,color});
export const domains:MacroDomain[]=[
{id:'tech',vi:'Công nghệ',en:'Tech',color:'#7DA3BB',labels:[label('Tech','Công nghệ','Tech','#7DA3BB')]},
{id:'beauty',vi:'Làm đẹp',en:'Beauty',color:'#DDAD95',labels:[label('Beauty_Review','Đánh giá làm đẹp','Beauty review','#DDAD95'),label('Beauty_Tutorial','Hướng dẫn làm đẹp','Beauty tutorial','#EBC1B0')]},
{id:'food',vi:'Ẩm thực',en:'Food',color:'#B0AEC6',labels:[label('Food_Cooking','Nấu ăn','Cooking','#B0AEC6'),label('Food_Review','Đánh giá ẩm thực','Food review','#CBC6DD')]},
{id:'fashion',vi:'Thời trang',en:'Fashion',color:'#EBC9AE',labels:[label('Fashion_Review','Đánh giá thời trang','Fashion review','#EBC9AE'),label('Fashion_Lookbook','Phối đồ','Lookbook','#DAB297')]},
{id:'fitness',vi:'Sức khỏe & thể hình',en:'Fitness & Health',color:'#BF9FA5',labels:[label('Fitness_Workout','Tập luyện','Workout','#BF9FA5'),label('Fitness_Wellness','Sống khỏe','Wellness','#D7BCC2')]},
{id:'knowledge',vi:'Kiến thức',en:'Knowledge',color:'#BAD9E6',labels:[label('Knowledge_Study','Học tập','Study','#BAD9E6'),label('Knowledge_General','Kiến thức chung','General knowledge','#91B9CF')]},
{id:'lifestyle',vi:'Đời sống',en:'Lifestyle',color:'#8FA89B',labels:[label('Lifestyle_Travel','Du lịch','Travel','#8FA89B'),label('Lifestyle_Vlog','Vlog','Vlog','#BCD0BC')]},
{id:'entertainment',vi:'Giải trí',en:'Entertainment',color:'#D1B6A0',labels:[label('Entertainment_Sing','Ca hát','Singing','#D1B6A0'),label('Entertainment_Comedy','Hài','Comedy','#E5C4A9'),label('Entertainment_Dance','Nhảy','Dance','#C7A7BE'),label('Entertainment_Game','Trò chơi','Gaming','#AAAAC4')]},
{id:'sports',vi:'Thể thao',en:'Sports',color:'#A8BCCB',labels:[label('Sports','Thể thao','Sports','#A8BCCB')]},
{id:'commerce',vi:'Thương mại',en:'Commerce',color:'#D9C5D2',labels:[label('Commerce','Thương mại','Commerce','#D9C5D2')]},
{id:'others',vi:'Khác',en:'Others',color:'#C6C8BC',labels:[label('Others','Khác','Others','#C6C8BC')]}];
export const labels=domains.flatMap(d=>d.labels);
